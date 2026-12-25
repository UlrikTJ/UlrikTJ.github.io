"""Coupling simulation behind the website's optics page.

The structure is a stack of layers, each a core of some radius in a cladding. Light
enters in the fundamental mode at the bottom and couples into the fiber on top. The
solver functions come from Workspace/commands.py. Only m = 0 modes are used, so k_ml
and N_lm have a single row here.
"""
import base64
import io
from functools import lru_cache

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.linalg import eig, inv
from scipy.optimize import root_scalar
from scipy.special import jv

LEAD_IN = 3e-6  # extra waveguide to draw, in metres

# The website's colours: blue and orange for the two signs of the field.
BACKGROUND = '#0c1220'
TEXT = '#c3cede'
FIELD_COLORS = LinearSegmentedColormap.from_list(
    'field', ['#9ad4ff', '#2f8fe0', '#123a63', BACKGROUND, '#6b3412', '#f08a2c', '#ffdfa8'])

def N_lmcalc(m:int,k_ml,R:float):
    return -R**2/2*jv(m-1, k_ml[m]*R)*jv(m+1, k_ml[m]*R)

def find_bessel_zeros(m:int, max_zeros, max_range=10000):
    zeros = []
    initial_guesses = np.arange(1, max_range, 1)  # Guesses in range 1 to max_range for the zeros
    for guess in initial_guesses:
        def bessel_for_rootfinding(x):
            return jv(m, x)
        if bessel_for_rootfinding(guess) * bessel_for_rootfinding(guess + 1) < 0:
            sol = root_scalar(bessel_for_rootfinding, bracket=[guess, guess + 1], method='brentq')
            if sol.converged and len(zeros) < max_zeros:
                zeros.append(sol.root)
            elif len(zeros) >= max_zeros:  # Stop once we find enough zeros
                break
    return zeros

@lru_cache(maxsize=16)
def bessel_zeros(count):
    return np.array(find_bessel_zeros(0, count))

def overlap_matrix(r, R, k_l):
    """Integral of J0(k1 r') J0(k2 r') r' dr' from r to R, for every pair of modes.

    This is jinte0 from Workspace/commands.py for all pairs at once.
    """
    k1, k2 = k_l[:, None], k_l[None, :]

    def edge(x):
        return x*(k2*jv(-1, k2*x)*jv(0, k1*x) - k1*jv(-1, k1*x)*jv(0, k2*x))

    def diagonal(x):
        return x**2/2*(jv(0, k_l*x)**2 - jv(-1, k_l*x)*jv(1, k_l*x))

    difference = k1**2 - k2**2
    np.fill_diagonal(difference, 1)  # avoids 0/0; the diagonal is set below
    result = (edge(R) - edge(r))/difference
    np.fill_diagonal(result, diagonal(R) - diagonal(r))
    return result

def big0finder(m:int,size,n1,n2,r:float,R:float,k_ml,N_lm,k):
    norm = np.sqrt(np.outer(N_lm[m], N_lm[m]))
    overlap = n1**2*overlap_matrix(0, r, k_ml[m]) + n2**2*overlap_matrix(r, R, k_ml[m])
    return k**2/norm*overlap - np.diag(k_ml[m]**2)

def Ncalc(l,m:int,R,k_ml):
    return -R**2/2*jv(m-1,k_ml[m][l]*R)*jv(m+1,k_ml[m][l]*R)
    
def beta2cfromfinal0(finalO):
    eigenvalues, eigenvectors = eig(finalO)
    eigsorted = np.sort(eigenvalues)
    eigfuncsorted = eigenvectors[:,np.argsort(eigenvalues)]
    eigvaldec = eigsorted[::-1] #beta^2 list
    eigfuncdec = eigfuncsorted[:,::-1] #c list
    return eigvaldec, eigfuncdec.T

def getabetaclist(mlist,size,n1,n2,rWG,R,k_ml,N_lm,k):
    # betalist = [0]*(max(mlist)+1)
    # clist = [0]*len(betalist)
    # for i in mlist:
    betalist, clist = beta2cfromfinal0(big0finder(mlist,size,n1,n2,rWG,R,k_ml,N_lm,k))
    return betalist,clist

def sqrtbeta(betalis):
    a = betalis.copy()
    for i in range(len(betalis)):
        a[i] = np.sqrt(betalis[i])
    return a
def PropogationMatrix(betalist,deltaz):
    size = len(betalist)
    Pmatrix = np.zeros((size,size),dtype=complex)
    for i in range(size):
        Pmatrix[i][i] = np.exp(1j*betalist[i]*deltaz)
    return Pmatrix
def T_R_calc(bclist, i,dir): #start index and direction, +1,-1
    c1 = bclist[i][1].T
    c2 = bclist[i+dir][1].T
    B1matrix = np.diag(bclist[i][0])
    B2matrix = np.diag(bclist[i+dir][0])
    ulrik =  c2 @ B2matrix @ np.linalg.inv(c2)  
    Rval = np.linalg.inv(c1 @ B1matrix + ulrik @ c1) @ (c1 @ B1matrix - ulrik @ c1)
    Tval = np.linalg.inv(c2) @ c1 + np.linalg.inv(c2) @ c1 @ Rval
    return Rval,Tval

def getpropagationmatrices(bclist, hlist):
    size = len(bclist)
    matrices = [0]*size
    for i in range(size):
        matrices[i] = PropogationMatrix(bclist[i][0], (hlist[i+1]-hlist[i]))
    return matrices
def get_T_R_list(bclist):
    size = len(bclist)-1
    forT,forR,backT,backR = [0]*size,[0]*size,[0]*size,[0]*size
    for i in range(size):
        forR[i],forT[i] = T_R_calc(bclist,i,1)
        backR[i],backT[i] = T_R_calc(bclist,i+1,-1)
    return forT,forR,backT,backR

def SRT1_3(R21,R12,T21,P2,R23,T12,T23): #R21,R12,T21,P2,R23,T12,T23
    ICMatrix= inv(np.identity(len(R12[0])) - R21 @ P2 @ R23 @ P2)
    return R12 + T21@P2@R23@P2@ICMatrix@T12, T23@P2@ICMatrix@T12
def getSTSR1_Q(Plist,forT,forR,backT,backR):
    STlist,SRlist,STrevlist,SRrevlist = [0]*len(forT),[0]*len(forT),[0]*len(forT),[0]*len(forT) #gives Ri1 kinda stuff for rev
    STlist[0], SRlist[0],STrevlist[0],SRrevlist[0] = forT[0],forR[0],backT[0],backR[0]
    for i in range(len(forT)-1):
        P2,R12,R23,T12,T23,T21,R21= Plist[i+1],SRlist[i],forR[i+1],STlist[i],forT[i+1],STrevlist[i],SRrevlist[i]
        SRlist[i+1],STlist[i+1] = SRT1_3(R21,R12,T21,P2,R23,T12,T23) #R12,T21,P2,R23,T12
        SRrevlist[i+1],STrevlist[i+1] = SRT1_3(R23,backR[i+1],T23,P2,R21,backT[i+1],T21)
    return STlist,SRlist,STrevlist,SRrevlist
def ABQ(Pq,SRq1,SRqQ,ST1q,a1):
    a = inv(np.identity(len(Pq))-SRq1@Pq@SRqQ@Pq)@ST1q@a1
    b = inv(np.identity(len(Pq))-SRqQ@Pq@SRq1@Pq)@SRqQ@Pq@ST1q@a1
    return a,b
def ABlist(Plist,SRlist,STlist,SRrevlist,start,SRrevlist3):
    size = len(Plist)
    a1 = Plist[0]@start
    a,b = [0]*size,[0]*size
    a[0],b[0],a[-1],b[-1] = start, SRlist[-1]@a1, STlist[-1]@a1, np.zeros(len(a1))
    for i in range(1,size-1):
        a[i],b[i] = ABQ(Plist[i],SRrevlist3[i-1],SRrevlist[i],STlist[i-1],a1)
    return a,b
def Pcalc(betac):
    beta = betac[0][0]
    c = betac[1][0]
    sumc = 0
    for mode in c:
        sumc += abs(mode)**2
    return np.real(beta*sumc)

def solve_stack(n1list, n2list, Rvalues, hlist, R, size, k):
    """Solve a stack of layers; hlist holds the heights of the layer boundaries.

    Returns the efficiency (0-1) and what field_distribution needs to draw the field.
    """
    start = np.zeros(size)
    start[0] = 1
    k_ml = bessel_zeros(size)[None, :]/R
    N_lm = N_lmcalc(0, k_ml, R)[None, :]
    bclist = []
    for n1, n2, rWG in zip(n1list, n2list, Rvalues):
        betalist, clist = getabetaclist(0, size, n1, n2, rWG, R, k_ml, N_lm, k)
        bclist.append([sqrtbeta(betalist), clist])
    Plist = getpropagationmatrices(bclist, hlist)
    forT, forR, backT, backR = get_T_R_list(bclist)
    STlist, SRlist, STrevlist, SRrevlist = getSTSR1_Q(Plist, forT, forR, backT, backR)

    a_q = STlist[-1]@Plist[0]@start
    efficiency = abs(a_q[0])**2*Pcalc(bclist[-1])/Pcalc(bclist[0])

    _, _, _, SRrevlist2 = getSTSR1_Q(Plist[::-1], backT[::-1], backR[::-1], forT[::-1], forR[::-1])
    alist, blist = ABlist(Plist, SRlist, STlist, SRrevlist2[::-1], start, SRrevlist)
    return efficiency, (alist, blist, bclist, k_ml)

def field_distribution(dim, solution, hlist, R):
    """Electric field on a dim x dim grid over (height, position across the core)."""
    alist, blist, bclist, k_ml = solution
    z_vals = np.linspace(hlist[0], hlist[-1], dim)
    r_vals = np.linspace(-R, R, dim)[dim//2:]
    f_vals = jv(0, np.outer(k_ml[0], r_vals))/Ncalc(slice(None), 0, R, k_ml)[:, None]
    field = np.zeros((dim, dim), dtype=complex)
    layers = np.clip(np.searchsorted(hlist, z_vals, side='left') - 1, 0, len(bclist) - 1)
    for ind in np.unique(layers):
        betas, clist = bclist[ind]
        rows = layers == ind
        z = z_vals[rows][:, None]
        amplitudes = (np.exp(1j*betas*(z - hlist[ind]))*alist[ind]
                      + np.exp(1j*betas*(hlist[ind+1] - z))*blist[ind])
        field[rows, dim//2:] = amplitudes@(clist@f_vals)
    field[:, dim//2-1::-1] = field[:, dim//2:]  # m = 0 is symmetric around the axis
    return field

def encode_heatmap(field, R, hlist, Rvalues):
    """PNG of the field, with light travelling left to right and the cores outlined."""
    # Figure rather than pyplot: pyplot isn't thread safe and keeps figures alive.
    fig = Figure(figsize=(9, 4.4), facecolor=BACKGROUND)
    ax = fig.subplots()
    limit = np.percentile(abs(field), 99.7) or 1
    length = hlist[-1]*1e6
    ax.imshow(field.T, origin='lower', cmap=FIELD_COLORS, aspect='auto', vmin=-limit, vmax=limit,
              extent=[0, length, -R*1e6, R*1e6])
    for side in (1, -1):
        ax.stairs(side*np.array(Rvalues)*1e6, np.array(hlist)*1e6, baseline=None,
                  color='white', alpha=0.45, linewidth=0.8)
    view = min(R, max(3e-6, 2*max(Rvalues)))*1e6
    ax.set(xlim=(0, length), ylim=(-view, view), xlabel='Distance (μm)', ylabel='Width (μm)')
    ax.tick_params(colors=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.spines[:].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()

def build_stack(
    type_of_structure, inner_radius, n1, n2, taper_angle, n_ar,
    thickness_of_ar_coating, glass_distance, glass_index, glass_cladding_index, glass_size
):
    """Layers from bottom to top: structure, air gap, fiber."""
    if type_of_structure == 'taper':
        if taper_angle is None:
            raise ValueError("Taper angle must be provided for taper structures")
        sections = 20
        taper_height = inner_radius/np.tan(taper_angle*np.pi/360)  # half-angle, in radians
        Rvalues = [inner_radius] + [inner_radius*(sections - i - 1)/sections for i in range(sections - 1)]
        hlist = [0] + [inner_radius + taper_height/sections*(1/2 + i) for i in range(sections)]
        n1list = [n1]*sections
    elif type_of_structure == 'ar_coating':
        if n_ar is None or thickness_of_ar_coating is None:
            raise ValueError("AR coating index and thickness must be provided for AR coating structures")
        Rvalues = [inner_radius, inner_radius]
        hlist = [0, inner_radius, inner_radius + thickness_of_ar_coating]
        n1list = [n1, n_ar]
    elif type_of_structure == 'flat':
        Rvalues = [inner_radius]
        hlist = [0, inner_radius]
        n1list = [n1]
    else:
        raise ValueError(f"Unknown structure: {type_of_structure}")
    n2list = [n2]*len(n1list)

    # The gap is a layer with no core.
    Rvalues += [0, glass_size]
    n1list += [n1, glass_index]
    n2list += [n2, glass_cladding_index]
    gap_top = hlist[-1] + glass_distance
    hlist += [gap_top, gap_top*1.1]
    return n1list, n2list, Rvalues, hlist

def simulate_optical_structure(
    type_of_structure,
    inner_radius,
    outer_radius,
    n1,
    n2=1.0,
    taper_angle=None,
    n_ar=None,
    thickness_of_ar_coating=None,
    number_of_modes=100,
    glass_distance=1e-9,
    glass_index=1.49,
    glass_cladding_index=1.0,
    glass_size=1.8e-6,
    wavelength=950e-9,
    return_image=True
):
    """Return the coupling efficiency in percent and, optionally, a picture of the field."""
    n1list, n2list, Rvalues, hlist = build_stack(
        type_of_structure, inner_radius, n1, n2, taper_angle, n_ar,
        thickness_of_ar_coating, glass_distance, glass_index, glass_cladding_index, glass_size
    )
    # Draw a longer waveguide and fiber. Only their lengths change, and light enters in a
    # single mode, so this doesn't affect the efficiency.
    hlist = [0] + [h + LEAD_IN for h in hlist[1:-1]]
    hlist.append(hlist[-1] + max(8e-6, 0.35*hlist[-1]))
    efficiency, solution = solve_stack(
        n1list, n2list, Rvalues, hlist, outer_radius, number_of_modes, 2*np.pi/wavelength
    )
    result = {'efficiency': float(efficiency*100)}
    if return_image:
        field = np.real(field_distribution(1000, solution, hlist, outer_radius))
        result['heatmap'] = encode_heatmap(field, outer_radius, hlist, Rvalues)
    return result
