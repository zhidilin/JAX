#################################################################
#
# Track car state with Kalman filter and Rauch-Tung-Striebel
# smoother as in Examples 4.3 and 8.3 of the book
#
# Simo Sarkka (2013), Bayesian Filtering and Smoothing,
# Cambridge University Press.
#
# Last updated: 2022/09/06 23:09:41
# Modified by Zhidi Lin
# Animation added
#################################################################

import numpy as np
from numpy.linalg import cholesky, solve
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# define a linear state space model
def LGSSM(s, A, Q, H, m0, T):
    np.random.seed(33)
    steps = T
    X = np.zeros((steps, A.shape[0], 1))
    Y = np.zeros((steps, H.shape[0], 1))
    x = m0
    for k in range(steps):
        q = cholesky(Q) @ np.random.normal(size=(A.shape[0], 1))
        x = A @ x + q
        y = H @ x + s * np.random.normal(size=(2, 1))
        X[k] = x
        Y[k] = y
    return X, Y


# setup parameters
q = 1
dt = 0.1
s = 0.5
A = np.array([[1, 0, dt, 0],
              [0, 1, 0, dt],
              [0, 0, 1,  0],
              [0, 0, 0,  1]])

Q = q*np.array([[dt**3/3, 0, dt**2/2, 0],
                [0, dt**3/3, 0, dt**2/2],
                [dt**2/2, 0, dt,     0],
                [0, dt**2/2, 0,     dt]])

H = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]])

R = s**2*np.eye(2)
m0 = np.array([0,0,1,-1])[:,None]
P0 = np.eye(4)


##
# Simulate data
##
steps = 100
X, Y = LGSSM(s, A, Q, H, m0, steps)

##
# Kalman filter
##
m = m0
P = P0

m_ = m.shape[0]
y_ = len(Y)
p_1, p_2 = P.shape

kf_m = np.zeros((y_,m_,1))
kf_P = np.zeros((y_,p_1,p_2))
for k in range(len(Y)):
    m = A@m
    P = A@P@A.T + Q

    S = H@P@H.T + R
    K = solve(S.T, H@P.T).T
    m += K@(Y[k] - H@m)
    P -= K@S@K.T

    kf_m[k] = m
    kf_P[k] = P


rmse_raw = np.sqrt(np.mean(np.sum((Y - X[:,:2,:])**2, axis=1)))
rmse_kf = np.sqrt(np.mean(np.sum((kf_m[:,:2,:] - X[:,:2,:])**2, axis=1)))
print('Baseline:', rmse_raw)
print('KF:', rmse_kf)


##
# RTS smoother
##
ms = m
Ps = P
rts_m = np.zeros((y_,m_,1))
rts_P = np.zeros((y_,p_1,p_2))

rts_m[-1] = ms
rts_P[-1] = Ps
for k in range(y_-2, -1,-1):
    mp = A@kf_m[k]
    Pp = A@kf_P[k]@A.T + Q
    Ck = solve(Pp.T, A@kf_P[k].T).T
    ms = kf_m[k] + Ck@(ms - mp)
    Ps = kf_P[k] + Ck@(Ps - Pp)@Ck.T
    rts_m[k] = ms
    rts_P[k] = Ps


rmse_rts = np.sqrt(np.mean(np.sum((rts_m[:,:2,:] - X[:,:2,:])**2, axis=1)))
print('RTS:', rmse_rts)

rmse_rts_2 = np.sqrt(np.mean(np.sum((rts_m[:, 2:, :] - X[:, 2:, :])**2, axis=1)))
print('RTS_2:', rmse_rts_2)


##
# Generate Animation using Matplotlib
##
print("\nGenerating animation...")

# Set up the figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Determine the plot range
all_x = np.concatenate([X[:,0,0], Y[:,0,0], kf_m[:,0,0], rts_m[:,0,0]])
all_y = np.concatenate([X[:,1,0], Y[:,1,0], kf_m[:,1,0], rts_m[:,1,0]])
x_min, x_max = all_x.min() - 1, all_x.max() + 1
y_min, y_max = all_y.min() - 1, all_y.max() + 1

# Initialize plot elements for left subplot (trajectory)
ax1.set_xlabel('$x_1$')
ax1.set_ylabel('$x_2$')
ax1.set_title('Trajectory View')
ax1.set_xlim(x_min, x_max)
ax1.set_ylim(y_min, y_max)
ax1.grid(True, alpha=0.3)

# Full true trajectory (faded background)
ax1.plot(X[:,0,0], X[:,1,0], '--', color='gray', linewidth=2, label='True Trajectory (full)')

# Dynamic elements (will be updated)
true_line, = ax1.plot([], [], '-', color='green', linewidth=3, label='True (current)')
meas_scatter = ax1.scatter([], [], c='red', s=30, label='Measurements', alpha=0.7)
kf_line, = ax1.plot([], [], '-', color='blue', linewidth=2, label='Kalman Filter')
rts_line, = ax1.plot([], [], '-', color='orange', linewidth=2, label='RTS Smoother')
true_point = ax1.scatter([], [], c='green', s=100, marker='*', zorder=5, label='True Position')
kf_point = ax1.scatter([], [], c='blue', s=50, zorder=5, label='KF Position')
rts_point = ax1.scatter([], [], c='orange', s=50, zorder=5, label='RTS Position')

ax1.legend(loc='upper left', fontsize=8)

# Right subplot (position and velocity over time)
ax2.set_xlabel('Time step')
ax2.set_ylabel('Value')
ax2.set_title('Position & Velocity over Time')
ax2.grid(True, alpha=0.3)

# Dynamic elements for right subplot
pos_true_line, = ax2.plot([], [], '-', color='green', linewidth=2, label=r'True $x_0$')
pos_kf_line, = ax2.plot([], [], ':', color='blue', linewidth=2, label=r'KF $\hat{x}_0$')
pos_rts_line, = ax2.plot([], [], '--', color='orange', linewidth=2, label=r'RTS $\hat{x}_0$')

vel_true_line, = ax2.plot([], [], '-', color='darkgreen', linewidth=2, label=r'True $v_x$')
vel_kf_line, = ax2.plot([], [], ':', color='darkblue', linewidth=2, label=r'KF $\hat{v}_x$')
vel_rts_line, = ax2.plot([], [], '--', color='darkorange', linewidth=2, label=r'RTS $\hat{v}_x$')

ax2.legend(loc='upper left', fontsize=8)

time_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, ha='left', va='top', 
                     fontsize=12, fontweight='bold', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))


def init():
    """Initialize the animation."""
    true_line.set_data([], [])
    kf_line.set_data([], [])
    rts_line.set_data([], [])
    meas_scatter.set_offsets(np.empty((0, 2)))
    true_point.set_offsets(np.empty((0, 2)))
    kf_point.set_offsets(np.empty((0, 2)))
    rts_point.set_offsets(np.empty((0, 2)))
    
    pos_true_line.set_data([], [])
    pos_kf_line.set_data([], [])
    pos_rts_line.set_data([], [])
    vel_true_line.set_data([], [])
    vel_kf_line.set_data([], [])
    vel_rts_line.set_data([], [])
    
    time_text.set_text('')
    return (true_line, kf_line, rts_line, meas_scatter, true_point, kf_point, rts_point,
            pos_true_line, pos_kf_line, pos_rts_line, vel_true_line, vel_kf_line, vel_rts_line, time_text)


def update(frame):
    """Update function for animation."""
    # Left plot: Trajectory
    true_line.set_data(X[:frame+1, 0, 0], X[:frame+1, 1, 0])
    kf_line.set_data(kf_m[:frame+1, 0, 0], kf_m[:frame+1, 1, 0])
    rts_line.set_data(rts_m[:frame+1, 0, 0], rts_m[:frame+1, 1, 0])
    
    if frame > 0:
        meas_data = np.column_stack([Y[:frame+1, 0, 0], Y[:frame+1, 1, 0]])
        meas_scatter.set_offsets(meas_data)
    else:
        meas_scatter.set_offsets(np.empty((0, 2)))
    
    true_point.set_offsets([[X[frame, 0, 0], X[frame, 1, 0]]])
    kf_point.set_offsets([[kf_m[frame, 0, 0], kf_m[frame, 1, 0]]])
    rts_point.set_offsets([[rts_m[frame, 0, 0], rts_m[frame, 1, 0]]])
    
    # Right plot: Position and Velocity
    times = np.arange(frame + 1)
    pos_true_line.set_data(times, X[:frame+1, 0, 0])
    pos_kf_line.set_data(times, kf_m[:frame+1, 0, 0])
    pos_rts_line.set_data(times, rts_m[:frame+1, 0, 0])
    
    vel_true_line.set_data(times, X[:frame+1, 2, 0])
    vel_kf_line.set_data(times, kf_m[:frame+1, 2, 0])
    vel_rts_line.set_data(times, rts_m[:frame+1, 2, 0])
    
    # Update time text
    time_text.set_text(f'Time Step: {frame}/{steps-1}')
    
    return (true_line, kf_line, rts_line, meas_scatter, true_point, kf_point, rts_point,
            pos_true_line, pos_kf_line, pos_rts_line, vel_true_line, vel_kf_line, vel_rts_line, time_text)


# Create animation
ani = animation.FuncAnimation(fig, update, frames=steps, init_func=init,
                              blit=True, interval=50, repeat=True)

# Save as GIF
gif_path = '/workspace/kalman_animation.gif'
print(f"Saving animation to {gif_path}...")
ani.save(gif_path, writer='pillow', fps=20)

print(f"Animation saved to: {gif_path}")
print(f"Total frames: {steps}")

# Also save as MP4 if ffmpeg is available
try:
    mp4_path = '/workspace/kalman_animation.mp4'
    print(f"Saving MP4 to {mp4_path}...")
    ani.save(mp4_path, writer='ffmpeg', fps=20, extra_args=['-vcodec', 'libx264'])
    print(f"MP4 saved to: {mp4_path}")
except Exception as e:
    print(f"Could not save MP4 (ffmpeg may not be installed): {e}")

plt.close()
print("Done!")
