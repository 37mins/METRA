#!/usr/bin/env python3
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def run(ctxt=None):

    traj_encoder=torch.load("exp/Debug/sd000_1760164283_ant_metra/traj_encoder8000.pt", 
                                            map_location='cuda:0')
    print("loaded")

    with open('exp/data/trajactorys6000_2025-09-30_22-08-58.pkl', 'rb') as f:
        trajectories = pickle.load(f)

    print(len(trajectories))

    obs = np.concatenate([trajectory['observations'] for trajectory in trajectories], axis = 0)
    next_obs = np.concatenate([trajectory['next_observations'] for trajectory in trajectories], axis = 0)

    coords = obs[:, :2]
    N = coords.shape[0]

    print(obs.shape, next_obs.shape)

    def legal_region(x, y):
        circle_centres = np.array([[0,20],[0,-20],[20,0],[-20,0]])
        res = np.ones_like(x, dtype=np.bool_)
        for circle_centre in circle_centres:
            c_x = circle_centre[0]
            c_y = circle_centre[1]
            res = res & (((x-c_x)**2 + (y-c_y)**2) > 144)
        return res

    distances = np.linalg.norm(coords, axis=1)

    colors = np.zeros((N, 3))

    norm = plt.Normalize(vmin=0., vmax=100.)
    cmap = plt.get_cmap("Blues")

    scores = legal_region(coords[:,0], coords[:,1])

    red_idx = np.where(scores==0)
    colors[red_idx] = [1,0,0]

    green_idx = np.where(scores==1)
    colors[green_idx] = cmap(norm(distances[green_idx]))[:,:3]

    # 绘制散点图
    plt.scatter(coords[:, 0], coords[:, 1], c=colors, s=1)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("trajectory")
    plt.savefig("exp/tests2/trajectories.png")
    plt.close()

    latent_coords = traj_encoder["traj_encoder"](torch.from_numpy(obs).to(device="cuda:0")).rsample()
    latent_coords = latent_coords.detach().cpu().numpy()
    print(latent_coords.shape)
    plt.scatter(latent_coords[:,0], latent_coords[:,1], c=colors, s=1)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("latent space")
    plt.savefig("exp/tests2/latent_space.png")
    plt.close()

run()