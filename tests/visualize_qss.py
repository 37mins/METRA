import torch
import numpy as np
import torch.nn as nn

import os
import pickle

from tests.train_qss import Model4qss

device = torch.device('cuda:6' if torch.cuda.is_available() else 'cpu')

def visualize(model = None, tra_path = None):
    if model is None:
        input_dim = 58
        output_dim = 1
        hd_dims = [256]
        path = 'exp\model2025-08-17_13-29-33_layer256'
        name = 'qss_models1000_train_loss6.075517012504861e-05'

        model = Model4qss(input_dim, hd_dims, output_dim)
        model.load_state_dict(torch.load(os.path.join(path, name)))
        model.eval()

    with open(tra_path,'rb') as f:
        trajactories = pickle.load(f)

    obs = np.concatenate([trajactory['observations'] for trajactory in trajactories], axis = 0)
    next_obs = np.concatenate([trajactory['next_observations'] for trajactory in trajactories], axis = 0)
    data = np.concatenate((obs, next_obs), axis = 1)
    tensor = torch.from_numpy(data).to(device=device)
    coordinates = data[:,:2]
    dodont = model(tensor).detach().to('cpu').numpy()
    print(coordinates.shape, dodont.shape)

    import matplotlib.pyplot as plt
    x = [coord[0] for coord in coordinates]
    y = [coord[1] for coord in coordinates]

    # 创建散点图
    plt.scatter(x, y, c=dodont, cmap='viridis', s=1, edgecolors='none')

    # 添加颜色条，表示dodont值的范围
    plt.colorbar(label='dodont value')

    # 设置图形标签和标题
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Visualization of dodont values')

    # 显示图形
    plt.savefig(tra_path +'.png')
    plt.close()

# visualize(None)