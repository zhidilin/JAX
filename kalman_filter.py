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
#################################################################

import numpy as np
from numpy.linalg import cholesky, solve
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import imageio
import os
import tempfile
from PIL import Image
import io
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Patch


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

# plot data
fig = go.Figure()
fig.add_scatter(x=X[:,0,0], y=X[:,1,0], name='Trajectory')
fig.add_scatter(x=Y[:,0,0], y=Y[:,1,0], mode='markers', name='Measurements')
fig.add_scatter(x=[X[0,0,0]], y=[X[0,1,0]], mode='markers', marker_size=12,  name='Starting', showlegend=True)
fig.layout.update(xaxis_title='$x_1$', yaxis_title='$x_2$', height=600)
fig.show()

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


# In[7]:
fig = go.Figure()
fig.add_scatter(x=X[:,0,0], y=X[:,1,0], name='Trajectory')
fig.add_scatter(x=Y[:,0,0], y=Y[:,1,0], mode='markers', name='Measurements')
fig.add_scatter(x=kf_m[:,0,0], y=kf_m[:,1,0], name='Filter Estimate')
fig.layout.update(xaxis_title='$x_1$', yaxis_title='$x_2$', height=600)
fig.show()


# In[36]:


fig = go.Figure()
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,0,0], name='$x_0$')
fig.add_scatter(x=np.linspace(1,100, 100), y=kf_m[:,0,0], name='$\hat{x}_0$')
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,1,0], name='$x_1$')
fig.add_scatter(x=np.linspace(1,100, 100), y=kf_m[:,1,0], name='$\hat{x}_1$')
fig.layout.update(xaxis_title='$t$', yaxis_title='$position$', height=600)
fig.show()
rmse_kf = np.sqrt(np.mean(np.sum((kf_m[:, :2, :] - X[:, :2, :])**2, axis=1)))
print('kf:', rmse_kf)


# In[35]:


fig = go.Figure()
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,2,0], name='$x_2$')
fig.add_scatter(x=np.linspace(1,100, 100), y=kf_m[:,2,0], name='$\hat{x}_2$')
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,3,0], name='$x_3$')
fig.add_scatter(x=np.linspace(1,100, 100), y=kf_m[:,3,0], name='$\hat{x}_3$')
fig.layout.update(xaxis_title='$t$', yaxis_title='$velocity$', height=600)
fig.show()
rmse_kf_2 = np.sqrt(np.mean(np.sum((kf_m[:, 2:, :] - X[:, 2:, :])**2, axis=1)))
print('kf_2:', rmse_kf_2)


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


# In[9]:
fig = go.Figure()
fig.add_scatter(x=X[:,0,0], y=X[:,1,0], name='Trajectory')
fig.add_scatter(x=Y[:,0,0], y=Y[:,1,0], mode='markers', name='Measurements')
fig.add_scatter(x=rts_m[:,0,0], y=rts_m[:,1,0], name='Smoother Estimate')
fig.layout.update(xaxis_title='$x_1$', yaxis_title='$x_2$', height=600)
fig.show()


# In[37]:
fig = go.Figure()
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,0,0], name='$x_0$')
fig.add_scatter(x=np.linspace(1,100, 100), y=rts_m[:,0,0], name='$\hat{x}_0$')
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,1,0], name='$x_1$')
fig.add_scatter(x=np.linspace(1,100, 100), y=rts_m[:,1,0], name='$\hat{x}_1$')
fig.layout.update(xaxis_title='$t$', yaxis_title='$position$', height=600)
fig.show()
rmse_rts = np.sqrt(np.mean(np.sum((rts_m[:, :2, :] - X[:, :2, :])**2, axis=1)))
print('RTS:', rmse_rts)


fig = go.Figure()
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,2,0], name='$x_2$')
fig.add_scatter(x=np.linspace(1,100, 100), y=rts_m[:,2,0], name='$\hat{x}_2$')
fig.add_scatter(x=np.linspace(1,100, 100), y=X[:,3,0], name='$x_3$')
fig.add_scatter(x=np.linspace(1,100, 100), y=rts_m[:,3,0], name='$\hat{x}_3$')
fig.layout.update(xaxis_title='$t$', yaxis_title='$velocity$', height=600)
fig.show()
rmse_rts_2 = np.sqrt(np.mean(np.sum((rts_m[:, 2:, :] - X[:, 2:, :])**2, axis=1)))
print('RTS_2:', rmse_rts_2)


##
# Generate Animation
##
print("\nGenerating animation...")

# Determine the plot range
all_x = np.concatenate([X[:,0,0], Y[:,0,0], kf_m[:,0,0], rts_m[:,0,0]])
all_y = np.concatenate([X[:,1,0], Y[:,1,0], kf_m[:,1,0], rts_m[:,1,0]])
x_min, x_max = all_x.min() - 1, all_x.max() + 1
y_min, y_max = all_y.min() - 1, all_y.max() + 1

frames = []
fps = 20

for t in range(steps):
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Trajectory View', 'Position & Velocity over Time'),
        specs=[[{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Left plot: Trajectory view
    # True trajectory (full path, faded)
    fig.add_scatter(x=X[:,0,0], y=X[:,1,0], name='True Trajectory', 
                    line=dict(color='gray', width=2, dash='dash'), 
                    row=1, col=1, showlegend=True)
    # True trajectory (up to current time)
    fig.add_scatter(x=X[:t+1,0,0], y=X[:t+1,1,0], name='True (current)', 
                    line=dict(color='green', width=3), 
                    row=1, col=1, showlegend=False)
    # Measurements (up to current time)
    if t > 0:
        fig.add_scatter(x=Y[:t+1,0,0], y=Y[:t+1,1,0], mode='markers', 
                        name='Measurements', marker=dict(color='red', size=6), 
                        row=1, col=1, showlegend=True)
    # Kalman Filter estimate (up to current time)
    fig.add_scatter(x=kf_m[:t+1,0,0], y=kf_m[:t+1,1,0], name='Kalman Filter', 
                    line=dict(color='blue', width=2), 
                    row=1, col=1, showlegend=True)
    # RTS Smoother estimate (up to current time)
    fig.add_scatter(x=rts_m[:t+1,0,0], y=rts_m[:t+1,1,0], name='RTS Smoother', 
                    line=dict(color='orange', width=2), 
                    row=1, col=1, showlegend=True)
    # Current position markers
    fig.add_scatter(x=[X[t,0,0]], y=[X[t,1,0]], mode='markers', 
                    name='True Position', marker=dict(color='green', size=12, symbol='star'), 
                    row=1, col=1, showlegend=True)
    fig.add_scatter(x=[kf_m[t,0,0]], y=[kf_m[t,1,0]], mode='markers', 
                    name='KF Position', marker=dict(color='blue', size=8), 
                    row=1, col=1, showlegend=False)
    fig.add_scatter(x=[rts_m[t,0,0]], y=[rts_m[t,1,0]], mode='markers', 
                    name='RTS Position', marker=dict(color='orange', size=8), 
                    row=1, col=1, showlegend=False)
    
    fig.update_xaxes(range=[x_min, x_max], title_text='$x_1$', row=1, col=1)
    fig.update_yaxes(range=[y_min, y_max], title_text='$x_2$', row=1, col=1)
    
    # Right plot: Position and Velocity over time
    # Position
    fig.add_scatter(x=np.arange(t+1), y=X[:t+1,0,0], name='True $x_0$', 
                    line=dict(color='green', width=2), row=1, col=2, showlegend=True)
    fig.add_scatter(x=np.arange(t+1), y=kf_m[:t+1,0,0], name='KF $\\hat{x}_0$', 
                    line=dict(color='blue', width=2, dash='dot'), row=1, col=2, showlegend=True)
    fig.add_scatter(x=np.arange(t+1), y=rts_m[:t+1,0,0], name='RTS $\\hat{x}_0$', 
                    line=dict(color='orange', width=2, dash='dash'), row=1, col=2, showlegend=True)
    
    # Velocity (scaled for visibility)
    fig.add_scatter(x=np.arange(t+1), y=X[:t+1,2,0], name='True $v_x$', 
                    line=dict(color='darkgreen', width=2), row=1, col=2, showlegend=True)
    fig.add_scatter(x=np.arange(t+1), y=kf_m[:t+1,2,0], name='KF $\\hat{v}_x$', 
                    line=dict(color='darkblue', width=2, dash='dot'), row=1, col=2, showlegend=True)
    fig.add_scatter(x=np.arange(t+1), y=rts_m[:t+1,2,0], name='RTS $\\hat{v}_x$', 
                    line=dict(color='darkorange', width=2, dash='dash'), row=1, col=2, showlegend=True)
    
    fig.update_xaxes(title_text='Time step', row=1, col=2)
    fig.update_yaxes(title_text='Value', row=1, col=2)
    
    fig.update_layout(
        height=500,
        title_text=f'Time Step: {t}/{steps-1}',
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.8)'),
        template='plotly_white'
    )
    
    # Convert plot to image
    img_bytes = fig.to_image(format="png", width=1200, height=600, scale=1)
    img = Image.open(io.BytesIO(img_bytes))
    frames.append(img)

# Save as GIF
gif_path = '/workspace/kalman_animation.gif'
frames[0].save(
    gif_path,
    save_all=True,
    append_images=frames[1:],
    duration=int(1000/fps),
    loop=0
)

print(f"Animation saved to: {gif_path}")
print(f"Total frames: {len(frames)}")
