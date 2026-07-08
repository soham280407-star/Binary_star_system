import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider

def W(x, y, z, h):
    #Gaussian Smoothing kernel
    r = np.sqrt(x**2 + y**2 + z**2)
    w = (1.0 / (h * np.sqrt(np.pi)))**3 * np.exp(-(r**2) / h**2)
    return w

def gradW(x, y, z, h):
    #Gradient of the Gaussian Smoothing kernel
    r = np.sqrt(x**2 + y**2 + z**2)
    n = -2 * np.exp(-(r**2) / h**2) / h**5 / (np.pi)**(3/2)
    return n * x, n * y, n * z

def getPairwiseSeparations(ri, rj):
    #pairwise separations between 2 sets of coordinates
    M, N = ri.shape[0], rj.shape[0]
    rix, riy, riz = ri[:, 0].reshape((M, 1)), ri[:, 1].reshape((M, 1)), ri[:, 2].reshape((M, 1))
    rjx, rjy, rjz = rj[:, 0].reshape((N, 1)), rj[:, 1].reshape((N, 1)), rj[:, 2].reshape((N, 1))
    return rix - rjx.T, riy - rjy.T, riz - rjz.T

def getDensity(r, pos, m, h):
    #Density at sampling locations from SPH particle distribution
    M = r.shape[0]
    dx, dy, dz = getPairwiseSeparations(r, pos)
    return np.sum(m * W(dx, dy, dz, h), 1).reshape((M, 1))

def getPressure(rho, k, n):
    #Equation of State
    return k * rho**(1 + 1/n)

def getAcc(pos, vel, m, h, k, n_poly, nu, M1, M2, G, omega, R1, R2, R_COM, softening):
    #acceleration on each SPH particle in the rotating frame
    N = pos.shape[0]

    # Hydrodynamic pressure forces
    rho = getDensity(pos, pos, m, h)
    P = getPressure(rho, k, n_poly)
    dx, dy, dz = getPairwiseSeparations(pos, pos)
    dWx, dWy, dWz = gradW(dx, dy, dz, h)

    ax = -np.sum(m * (P/rho**2 + P.T/rho.T**2) * dWx, 1).reshape((N, 1))
    ay = -np.sum(m * (P/rho**2 + P.T/rho.T**2) * dWy, 1).reshape((N, 1))
    az = -np.sum(m * (P/rho**2 + P.T/rho.T**2) * dWz, 1).reshape((N, 1))

    # Binary Stars Gravity 
    dx1, dy1, dz1 = (pos[:,0]-R1[0]).reshape((N,1)), (pos[:,1]-R1[1]).reshape((N,1)), (pos[:,2]-R1[2]).reshape((N,1))
    dist1_sq = dx1**2 + dy1**2 + dz1**2
    
    dx2, dy2, dz2 = (pos[:,0]-R2[0]).reshape((N,1)), (pos[:,1]-R2[1]).reshape((N,1)), (pos[:,2]-R2[2]).reshape((N,1))
    dist2_sq = dx2**2 + dy2**2 + dz2**2

    gx = -G * (M1 * dx1 / (dist1_sq + softening)**1.5 + M2 * dx2 / (dist2_sq + softening)**1.5)
    gy = -G * (M1 * dy1 / (dist1_sq + softening)**1.5 + M2 * dy2 / (dist2_sq + softening)**1.5)
    gz = -G * (M1 * dz1 / (dist1_sq + softening)**1.5 + M2 * dz2 / (dist2_sq + softening)**1.5)

    # Centrifugal Force 
    cent_x = (omega**2 * (pos[:, 0] - R_COM[0])).reshape((N, 1))
    cent_y = (omega**2 * (pos[:, 1] - R_COM[1])).reshape((N, 1))
    cent_z = np.zeros((N, 1))

    # Coriolis Force
    cor_x = (2 * omega * vel[:, 1]).reshape((N, 1))
    cor_y = (-2 * omega * vel[:, 0]).reshape((N, 1))
    cor_z = np.zeros((N, 1))

    # Total accelerations
    a = np.hstack((ax, ay, az))
    a += np.hstack((gx, gy, gz))
    a += np.hstack((cent_x, cent_y, cent_z))
    a += np.hstack((cor_x, cor_y, cor_z))
    a -= nu * vel 

    return a

def main():
    # Initial Parameters 
    M1_init = 5.0
    M2_init = 2.0
    R_init = 2.3
    G = 0.18

    # Simulation parameters
    N = 700  
    tEnd = 20
    dt = 0.04
    M_gas = 1.0  
    h = 0.15 
    k = 0.1 
    n_poly = 1  
    nu = 0.5 
    softening = 0.1 

    # derived parameters
    omega_init = np.sqrt(G * (M1_init + M2_init) / R_init**3)
    R1_init = np.array([-M2_init * R_init / (M1_init + M2_init), 0.0, 0.0]) 
    R2_init = np.array([M1_init * R_init / (M1_init + M2_init), 0.0, 0.0])
    R_COM_init = np.array([0.0, 0.0, 0.0])

    # Initial Conditions
    np.random.seed(42)
    m = M_gas / N
    pos = np.random.randn(N, 3) * 1.5 
    pos[:, 2] *= 0.1 
    vel = np.zeros(pos.shape)

    acc = getAcc(pos, vel, m, h, k, n_poly, nu, M1_init, M2_init, G, omega_init, R1_init, R2_init, R_COM_init, softening)
    Nt = int(np.ceil(tEnd / dt))

    # Animation
    fig, ax = plt.subplots(figsize=(6, 8), dpi=100)
    plt.subplots_adjust(bottom=0.3) 

    ax.set(xlim=(-5, 5), ylim=(-5, 5)) 
    ax.set_aspect("equal", "box")
    ax.set_facecolor("black")
    
    star1 = ax.scatter([R1_init[0]], [R1_init[1]], c='yellow', s=M1_init*50, edgecolors='white', zorder=5)
    star2 = ax.scatter([R2_init[0]], [R2_init[1]], c='orange', s=M2_init*50, edgecolors='white', zorder=5)
    com_marker = ax.scatter([0], [0], c='white', marker='+', s=150, zorder=6, linewidths=2) # Center of mass marker
    
    gas_scatter = ax.scatter([], [], cmap=plt.cm.cool, s=15, alpha=0.6)
    title = ax.set_title("Binary System SPH Simulation (t=0.00)", color='white')

    # Sliders
    ax_m1 = plt.axes([0.2, 0.15, 0.65, 0.03])
    ax_m2 = plt.axes([0.2, 0.10, 0.65, 0.03])
    ax_r  = plt.axes([0.2, 0.05, 0.65, 0.03])
    
    slider_m1 = Slider(ax_m1, 'Mass 1', 0.1, 15.0, valinit=M1_init, color='yellow')
    slider_m2 = Slider(ax_m2, 'Mass 2', 0.1, 15.0, valinit=M2_init, color='orange')
    slider_r  = Slider(ax_r, 'Distance (R)', 1.0, 8.0, valinit=R_init, color='lightcyan')

    state = {'pos': pos, 'vel': vel, 'acc': acc, 't': 0}

    def update(frame):
        p = state['pos']
        v = state['vel']
        a = state['acc']
        time = state['t']

        M1 = slider_m1.val
        M2 = slider_m2.val
        R_bin = slider_r.val

        omega = np.sqrt(G * (M1 + M2) / R_bin**3)
        
        # Anchor the stars' physical placement to the initial conditions
        R1 = np.array([-M2_init * R_bin / (M1_init + M2_init), 0.0, 0.0]) 
        R2 = np.array([M1_init * R_bin / (M1_init + M2_init), 0.0, 0.0])
        
        # Calculate the new center of mass
        R_COM = (M1 * R1 + M2 * R2) / (M1 + M2)

        # Update visuals for the stars and the COM marker
        star1.set_offsets([[R1[0], R1[1]]])
        star1.set_sizes([M1 * 50])
        star2.set_offsets([[R2[0], R2[1]]])
        star2.set_sizes([M2 * 50])
        com_marker.set_offsets([[R_COM[0], R_COM[1]]])

        # update
        v += a * dt / 2
        p += v * dt
        a = getAcc(p, v, m, h, k, n_poly, nu, M1, M2, G, omega, R1, R2, R_COM, softening)
        v += a * dt / 2
        time += dt

        state['pos'], state['vel'], state['acc'], state['t'] = p, v, a, time

        rho = getDensity(p, p, m, h)
        cval = np.minimum((rho - np.min(rho)) / (np.max(rho) - np.min(rho) + 1e-5), 1).flatten()

        gas_scatter.set_offsets(p[:, :2])
        gas_scatter.set_array(cval)
        title.set_text(f"Interactive Binary SPH (t={time:.2f})")

        return gas_scatter, star1, star2, com_marker, title

    ani = animation.FuncAnimation(fig, update, frames=Nt, interval=20, blit=False)
    plt.show()

if __name__ == "__main__":
    main()
