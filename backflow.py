import jax
import jax.numpy as jnp
#import nnx
import flax
import netket as nk
import netket.experimental as nkx
import netket as nk
from netket.operator import AbstractOperator
import itertools, numpy as np, jax.numpy as jnp
from flax import nnx
import netket as nk
#from netket.experimental.models import MultiSlater2nd
from netket.operator.fermion import destroy as c
from netket.operator.fermion import create as cdag
from netket.operator.fermion import number as nc
from netket.vqs import FullSumState
from netket.operator import Heisenberg as heis
from scipy.sparse.linalg import eigsh
from netket.sampler.rules.exchange import compute_clusters
from netket.operator import LocalOperator
from netket.operator import DiscreteOperator
import numpy as np
from netket.hilbert.constraint import DiscreteHilbertConstraint
from netket.utils import struct
from netket.hilbert import SpinOrbitalFermions
from netket.sampler.rules import ExchangeRule
from netket.sampler.rules import FermionHopRule
import netket.operator._fermion2nd as nko
import jax.nn.initializers as init
from flax import nnx
from jax.nn.initializers import lecun_normal
from typing import Any
from functools import partial
from netket.sampler.rules import MetropolisRule
from netket.operator.fermion import identity
from flax import linen as nn
from netket.operator import DiscreteJaxOperator
#import netket.jax.logdet_cmplx as _logdet_cmplx

DType = Any
default_kernel_init = lecun_normal()

#Note that the netket library uses the log of the wavefunction, so in the code we manipulate these logarithms.

#=================== constructing the backflow architecture =================================================================================================================================

#takes the log of the determinant of a matrix A 
def _logdet_cmplx(A):
    sign, logabsdet = jnp.linalg.slogdet(A)
    return logabsdet.astype(complex) + jnp.log(sign.astype(complex))


#Here we implement the Neural BackFlow architecture (using the code from the netket tutorial to build upon)
class LogNeuralBackflow(nnx.Module):

    #In this architecture we must use spin-orbitals to maintain compatibility (the architecture is determinant based and so are spin-orbitals)
    #Thus we shall have two spin-orbitals per orbital, so for a LxL lattice we have 2(LxL) spin-orbitals
    #Note that the state vector uses the blocked scheme (occupation numbers for spin-orbitals are block separated), i.e, x=(n_up1, n_up2,...,n_upN, n_down1, ...n_downN)
    hilbert: nk.hilbert.SpinOrbitalFermions

    def __init__(self, hilbert, hidden_units: int, kernel_init=default_kernel_init, param_dtype=complex, n_layers=4,*,rngs: nnx.Rngs,):
        self.hilbert = hilbert
        
        # To generate random numbers we need to extract the key from the `rngs` object.
        key = rngs.params()
        
        #The N x Nf matrix of the orbitals (that is, N orbitals x Nfermions)
        #This matrix has actually size 2N x Nf because we are using spin-orbitals
        self.M = nnx.Param(kernel_init(key,(2*self.hilbert.n_orbitals, self.hilbert.n_fermions,), param_dtype,))
        
        layers = []

        in_dim = 2*hilbert.n_orbitals #input dimensions
        small_init=init.normal(stddev=0.05) #initialize the kernel based on a normal distribution

        for _ in range(n_layers): #hidden layers
            layers.append(
                nnx.Linear(
                    in_features=in_dim,
                    out_features=hidden_units,
                    param_dtype=param_dtype,
                    kernel_init=small_init,
                    rngs=rngs,
                )
            )
            layers.append(jax.nn.gelu)
            in_dim = hidden_units #for the next layers, the input dimension is hidden_units (the network is fully connected)

        #final layer
        layers.append(
            nnx.Linear(
                in_features=in_dim,
                out_features=2*hilbert.n_orbitals * hilbert.n_fermions,
                param_dtype=param_dtype,
                kernel_init=small_init,
                rngs=rngs,
            )
        )

        #Construct the Backflow. Takes as input strings of N occupation numbers, outputs an N x Nf matrix
        #that modifies the bare orbitals. 
        self.backflow = nnx.Sequential(*layers,lambda x: x.reshape(x.shape[:-1] + (2*hilbert.n_orbitals, hilbert.n_fermions)))
        

    def __call__(self, n: jax.Array) -> jax.Array:
        def single_log_sd(n):
            F = self.backflow(n)
        
            M = self.M + F #The matrix F parametrized by the backflow now, modifies the bare orbitals matrix M
            R = n.nonzero(size=self.hilbert.n_fermions)[0]
            A = M[R]
            
           

            return _logdet_cmplx(A)

        
        if n.ndim == 1:
            return single_log_sd(n)
        return jax.vmap(single_log_sd)(n)


#Constraint to enforce the double occupation constarint
@struct.dataclass
class NoDoubleOcc(nk.hilbert.constraint.DiscreteHilbertConstraint):
    
    def __call__(self,x):

        N = x.shape[-1] // 2
        n_up   = x[..., :N]
        n_down = x[..., N:]

        return jnp.all((n_up + n_down) <= 1, axis=-1)

    def __hash__(self):
        return hash("NoDoubleOcc")

    def __eq__(self, other):
        return isinstance(other, NoDoubleOcc)
        

#Spin operators
def Sz(hi,up,down,site):
  return 1/2*(nc(hi, site, up) - nc(hi, site, down))

def Splus(hi,up,down,site):
  return cdag(hi, site,up)*c(hi, site,down)

def Sminus(hi,up,down,site):
  return cdag(hi, site,down)*c(hi, site,up)



@struct.dataclass
class FixedParticles(nk.hilbert.constraint.DiscreteHilbertConstraint):
    Np: int = struct.field(pytree_node=False)
    #n_sites: int = struct.field(pytree_node=False)

    def __call__(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)

        n = jnp.sum(x**2, axis=-1)
        return n == self.Np

    def __hash__(self):
        return hash(("FixedParticles", self.Np))

    def __eq__(self, other):
        return isinstance(other, FixedParticles) and self.Np == other.Np

#build the hamiltonian with Gutzwiller projected operators
#note that with this construction the hamiltonian itself is correct and forbids double occupation
#but in the local energy estimates access doubly occupied connections because internally netket uses each term in the sum separately.
#this makes using this hamiltonian a little bit slower.
def ham(hi,g,t,Jx,Jy):
    
    up, down = +1, -1
    ha = nko.FermionOperator2nd(hi)
    
    for u, v in g.edges():
        for sz in (up, down):
            
            hop_uv= cdag(hi, u, sz) @ (1-nc(hi,u,-sz)) @ (1-nc(hi,v,-sz)) @ c(hi, v, sz) #Gutzwiller projected hopping
            hop_vu= cdag(hi, v, sz) @ (1-nc(hi,v,-sz)) @ (1-nc(hi,u,-sz)) @ c(hi, u, sz) 
            
            ha+= -t * (hop_uv + hop_vu)
    

    for u,v in g.edges():
        print(u,v)
        if (u+v)%2==0: 
            J=Jx
            ha += J*Sz(hi,up,down,u)@Sz(hi,up,down,v)
            ha += 1/2*J*Splus(hi,up,down,u)@Sminus(hi,up,down,v)
            ha += 1/2*J*Sminus(hi,up,down,u)@Splus(hi,up,down,v)
            ha -= 1/4*J*(nc(hi,u,up) + nc(hi,u,down))@(nc(hi,v,up) + nc(hi,v,down))
        
        elif (u+v)%2!=0:
            J=Jy
            ha += J*Sz(hi,up,down,u)@Sz(hi,up,down,v)
            ha += 1/2*J*Splus(hi,up,down,u)@Sminus(hi,up,down,v)
            ha += 1/2*J*Sminus(hi,up,down,u)@Splus(hi,up,down,v)
            ha -= 1/4*J*(nc(hi,u,up) + nc(hi,u,down))@(nc(hi,v,up) + nc(hi,v,down))

    ha_conserving = nkx.operator.ParticleNumberConservingFermioperator2nd.from_fermionoperator2nd(ha) #convert the operator to reduce computational cost

    return ha_conserving


class ConstrainedHopExchangeRule(MetropolisRule):
    """Propose new configurations respecting the double occupation constraint"""

    clusters: jax.Array
    n_sites: int = struct.field(pytree_node=False)
    p_flip: float = struct.field(pytree_node=False) #spin flip probability

    #d_max defines that the neighbours considered are nth neighbours
    def __init__(self, hilbert, *, graph=None, clusters=None, d_max=1, p_flip=0.05):
        if not isinstance(hilbert, SpinOrbitalFermions):
            raise ValueError(
                "The hilbert space must be SpinOrbitalFermions"
            )
        if hilbert.n_spin_subsectors != 2:
            raise ValueError(
                "We assume two spin subsectors in a block scheme such that the first N is up and the last N is down "
            )
        if not (0.0 <= p_flip <= 1.0):
            raise ValueError("p_flip must be in [0, 1].")

        self.n_sites = hilbert.n_orbitals
        self.p_flip = float(p_flip)

        if clusters is None:
            if graph is None:
                raise ValueError("The clusters or graph must be given")
            clusters = compute_clusters(graph, d_max) #directly from netket. returns the clusters connected by d_max
        self.clusters = jnp.asarray(clusters)


    def transition(rule, sampler, machine, parameters, state, key, σ):
        n_chains = σ.shape[0]
        N = rule.n_sites
        p_flip = rule.p_flip
        ci, cj = rule.clusters[:, 0], rule.clusters[:, 1] #gets the connected sites in the computed clusters
        n_clusters = rule.clusters.shape[0]

        up, down = σ[..., :N], σ[..., N:] #up and down blocks
        different = (up[..., ci] != up[..., cj]) | (down[..., ci] != down[..., cj]) #indicates if its hoppable, degrees of freedom must be different. 

        keys = jnp.asarray(jax.random.split(key, n_chains))

        @jax.vmap
        def _propose(key, σ, mask):
            k_type, k_hop, k_flip = jax.random.split(key, 3)

            #============================= propose hop =========================================================
            has_move = mask.sum() > 0 #checks if there is an allowed move
            mask_f = mask.astype(jnp.float32) #converts to float to pass to random.choice

            p_hop = jnp.where(has_move, mask_f, jnp.ones_like(mask_f)) #hop probability
            #if has_move=True, p_hop=mask_f, else p_hop=[1,1,1,..] (to avoid NaN's)

            cluster = jax.random.choice(k_hop, a=jnp.arange(n_clusters), p=p_hop) #choose the hoppable cluster with probabilities p_hop
            si, sj = rule.clusters[cluster, 0], rule.clusters[cluster, 1]

            σh = σ
            for offset in (0, N):  #exchange the spin content of the sites
                a, b = σh[offset + si], σh[offset + sj]
                σh = σh.at[offset + si].set(b)
                σh = σh.at[offset + sj].set(a)

            up_h, down_h = σh[:N], σh[N:]
            different_h = (up_h[ci] != up_h[cj]) | (down_h[ci] != down_h[cj])
            # Hastings: q(σ'→σ)/q(σ→σ') = n(σ)/n(σ'); o fator (1-p_flip) cancela

            log_corr_h = jnp.log(mask.sum()) - jnp.log(different_h.sum()) #log(n_hoppable/n_hoppable')

            σh = jnp.where(has_move, σh, σ) #if there's no move allowed, it's the same configuration
            log_corr_h = jnp.where(has_move, log_corr_h, 0.0)
            #============================================================================================================

            #====================================== propose local spin-flip =============================================

            occ = (σ[:N] + σ[N:]).astype(jnp.float32)
            has_occ = occ.sum() > 0
            p_occ = jnp.where(has_occ, occ, jnp.ones_like(occ))
            s = jax.random.choice(k_flip, a=jnp.arange(N), p=p_occ)

            #exchange the spins
            σf = σ.at[s].set(σ[N + s]).at[N + s].set(σ[s])
            #N_occ é o mesmo em σ e σ' -> log_corr = 0

            
            do_flip = jax.random.bernoulli(k_type, p_flip) & has_occ #considers a bernoulli dist. porbability p of succes and 1-p of failure
            #here we choose wheter the proposed move is gonnna be a hop or a spin flip. Default is p_flip=0.2, so 80% of the time the proposed
            #move will be a hop and 20% a spin flip. This helps to search the groundstate on different Sz sectors.

            σp = jnp.where(do_flip, σf, σh) 
            log_corr = jnp.where(do_flip, 0.0, log_corr_h)
            return σp, log_corr

        return _propose(keys, σ, different)

#Initializes a valid initial state
def get_legal_init_state(key, n_sites, n_up, n_down):

    key_up, key_down = jax.random.split(key)

    #Choose the up indices
    up_indices = jax.random.choice(
        key_up,
        n_sites,
        shape=(n_up,),
        replace=False
    )

    #Available sites
    available = jnp.setdiff1d(
        jnp.arange(n_sites),
        up_indices,
        size=n_sites - n_up
    )

    #Chooses the down indices from the available (empty) ones
    down_indices_local = jax.random.choice(
        key_down,
        n_sites - n_up,
        shape=(n_down,),
        replace=False
    )

    down_indices = available[down_indices_local]

    state = jnp.zeros(2 * n_sites, dtype=jnp.int8)

    state = state.at[up_indices].set(1)
    state = state.at[down_indices + n_sites].set(1)

    return state

class GutzwillerProjectedModel(nnx.Module):
    #In this piece of the code we project out the double occupied states
    #We do this by forcing a negative high number such as -1e23 (remember, we are dealing with logarithms)

    #We do not need this piece of code anymore, once we are not using this strategy. May be removed.
    def __init__(self, hilbert, n_sites, hidden_units, rngs: nnx.Rngs):
        self.hilbert = hilbert
        self.n_sites = n_sites
        self.hidden_units = hidden_units
        
        #self.kernel_init=init.normal(stddev=1e-4)
        # Initialize the Backflow model as a sub-module
        #self.base_model=MultiDetBackflow(hilbert=self.hilbert,hidden_units=self.hidden_units,rngs=rngs)
        self.base_model = LogNeuralBackflow(
            hilbert=self.hilbert, 
            hidden_units=self.hidden_units,
            #kernel_init=self.kernel_init, 
            rngs=rngs,
            
        )

    
    def __call__(self, x):
        #The model gives the log of the wavefunction
        logpsi = self.base_model(x)
        N=x.shape[-1]//2
        # In netket, the vector x is [up_1, up_2, ..., down_1, down_2, ...]
        # We check occupation of ups and downs
        
        n_up = x[..., :N]
        n_down = x[...,N:]

        #We check for double occupancy
        #double_occ = jnp.any((n_up > 0) & (n_down > 0), axis=-1)
        n=n_up+n_down
        double_occ=jnp.any(n>1,axis=-1)

        #Inserts a weight where there is double occupancy to project out the illegal states
        #logpsi = jnp.where(double_occ, complex(-1e15,0.0), logpsi)

        return logpsi


if __name__=="__main__":
    t=1
    Jx=1
    Jy=1
    Lx, Ly = 2, 2
    graph = nk.graph.Grid([Lx, Ly],pbc=True) #lattice as a graph
    
    n_up=1
    n_down=1

    hi = nk.hilbert.SpinOrbitalFermions(graph.n_nodes, s=1/2, n_fermions_per_spin=(n_up,n_down),constraint=NoDoubleOcc()) #Hilbert space using spin-orbitals
    
    ham = ham(hi, graph,t,Jx,Jy)
    
    rule=ConstrainedHopExchangeRule(hi,graph=graph)
    sampler = nk.sampler.MetropolisSampler(hi,rule=rule,n_chains=10)      
    model = GutzwillerProjectedModel(n_sites=graph.n_nodes,hilbert=hi,hidden_units=32,rngs=nnx.Rngs(3))

    n_chains = 10
    N = graph.n_nodes
    key = jax.random.PRNGKey(42)

    #Generate a batch states (one for each chain)
    keys = jax.random.split(key, n_chains)
    batch_init = jax.vmap(get_legal_init_state, in_axes=(0, None, None, None))(keys, N, n_up, n_down)
    
    vs = nk.vqs.MCState(sampler, model, n_samples=2**5, n_discard_per_chain=50)
    vs.sampler_state = vs.sampler_state.replace(σ=batch_init)
    vs.sampler_state = vs.sampler_state.replace(σ=batch_init)
    
    print(nk.__version__)
    # --- Optimizer ---
    optimizer = nk.optimizer.Sgd(learning_rate=0.05)
    sr = nk.optimizer.SR(qgt=nk.optimizer.qgt.QGTJacobianPyTree,mode='complex',diag_shift=0.01)
    

    # --- Run ---
    vmc = nk.driver.VMC(ham, optimizer, variational_state=vs,preconditioner=sr)
    vmc.run(n_iter=200)
