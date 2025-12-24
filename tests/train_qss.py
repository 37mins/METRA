import torch
import pickle
import numpy as np
import torch.nn as nn

import random
random.seed(0)

file_path = 'exp/data/trajactorys2000_2025-08-17_12-32-44.pkl'

def save_path_plot(paths, name):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 8))

    for i, trajectory in enumerate(paths):
        plt.plot(trajectory[:, 0], trajectory[:, 1], label=f'Trajectory {i+1}')

    # 添加标题和标签
    plt.title('Trajectories')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')

    # 显示图例
    plt.legend()
    plt.savefig(name)
    plt.close()

def save_tensor(trajactories, index, T, D):
    observations = np.concatenate([trajactories[i]['observations'] for i in index], axis = 0)
    next_observations = np.concatenate([trajactories[i]['next_observations'] for i in index], axis = 0)
    data = np.concatenate((observations, next_observations), axis = 1)
    tensor = torch.from_numpy(data)
    name = D + '_' + T
    torch.save(tensor, 'exp/data/'+ name +'_tensor.pt')
    print(tensor.shape)
    paths = [trajactories[i]['observations'][:, :2] for i in index]
    save_path_plot(paths, 'exp/data/'+ name + '_plot.png')

def prepare_data(file_path):
    with open(file_path, 'rb') as f:
        trajactories = pickle.load(f)

    dos_index = []
    donts_index = []

    for i in range(len(trajactories)):
        trajactory = trajactories[i]
        last_coordinates_y = trajactory['env_infos']['coordinates'][-1,1]
        if last_coordinates_y >= 0:
            dos_index.append(i)
        else:
            donts_index.append(i)

    ''' 
    print("dos_index:", dos_index)
    for do_index in dos_index:
        print(do_index,":", trajactories[do_index]['env_infos']['coordinates'][-1,:])
    print("donts_index:", donts_index)
    for dont_index in  donts_index:
        print(dont_index,":", trajactories[dont_index]['env_infos']['coordinates'][-1,:])
    '''
    # dos_index: [0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 18, 27, 28, 32, 35, 36, 37, 41, 42, 43, 46, 47]
    # donts_index: [4, 10, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 29, 30, 31, 33, 34, 38, 39, 40, 44, 45]
    

    # do4train_index = [2, 3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 18, 27, 28, 32, 35, 36, 37, 42, 43, 46, 47]
    # dont4train_index = [13, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 29, 30, 31, 33, 34, 38, 39, 40, 41, 44, 45]

    do4train_index = [2, 8, 14, 46]
    dont4train_index = [23, 24, 26, 45]
    do4eval_index = [1, 12]
    dont4eval_index = [16, 29]

    save_tensor(trajactories, do4train_index, T='train', D='dos')
    save_tensor(trajactories, dont4train_index, T='train', D='donts')
    save_tensor(trajactories, do4eval_index, T='eval', D='dos')
    save_tensor(trajactories, dont4eval_index, T='eval', D='donts')

# prepare_data(file_path)

class Model4qss(nn.Module):
    def __init__(self, input_dim, hd_dims, output_dim):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hd_dims[0]))
        layers.append(nn.ReLU())
        for i in range(len(hd_dims) - 1):
            layers.append(nn.Linear(hd_dims[i], hd_dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hd_dims[-1], output_dim))

        self.linears = nn.Sequential(*layers)

        self.norm = nn.Sigmoid()

    def forward(self, x, y = None):
        x = self.linears(x)
        x = self.norm(x)

        if y is not None:
            '''
            loss = y * torch.log(x) + (1 - y) * torch.log(1 - x)
            loss = - torch.mean(loss)
            '''
            loss = nn.BCELoss()(x.squeeze(), y)
            return x, loss
        else:
            return x

    def _forward(self, x):
        x = self.linears(x)
        x = self.norm(x)
        return x


device = 'cuda:6' if torch.cuda.is_available() else 'cpu'

def load_data():
    dos_tensor = torch.load('exp/data/dos_train_tensor.pt').to(device)
    dos_y = torch.ones(dos_tensor.shape[0]).to(device)
    donts_tensor = torch.load('exp/data/donts_train_tensor.pt').to(device)
    donts_y = torch.zeros(donts_tensor.shape[0]).to(device)

    print("dos_tensor:", dos_tensor.shape)
    print("dos_y:", dos_y.shape)
    print("donts_tensor:", donts_tensor.shape)
    print("donts_y:", donts_y.shape)

    tensor = torch.cat((dos_tensor, donts_tensor), dim=0)
    y = torch.cat((dos_y, donts_y), dim = 0)

    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(tensor, y)
    dataloader = DataLoader(dataset, batch_size=512, shuffle=True)

    print(len(dataloader))
    return dataloader


def load_data_eval():
    dos_tensor_eval = torch.load('exp/data/dos_eval_tensor.pt').to(device)
    dos_y_eval = torch.ones(dos_tensor_eval.shape[0]).to(device)
    donts_tensor_eval = torch.load('exp/data/donts_eval_tensor.pt').to(device)
    donts_y_eval = torch.zeros(donts_tensor_eval.shape[0]).to(device)

    print("dos_tensor_eval:", dos_tensor_eval.shape)
    print("dos_y_eval:", dos_y_eval.shape)
    print("donts_tensor_eval:", donts_tensor_eval.shape)
    print("donts_y_eval:", donts_y_eval.shape)

    tensor_eval = torch.cat((dos_tensor_eval, donts_tensor_eval), dim=0)
    y_eval = torch.cat((dos_y_eval, donts_y_eval), dim = 0)

    from torch.utils.data import DataLoader, TensorDataset
    dataset_eval = TensorDataset(tensor_eval, y_eval)
    dataloader_eval = DataLoader(dataset_eval, batch_size=128, shuffle=True)

    print(len(dataloader_eval))
    return dataloader_eval


# dataloader = load_data()
# eval_dataloader = load_data_eval()


def eval_classifier(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, y in dataloader:
            data, y = data.to(device), y.to(device)
            x = model(data)
            preds = (x > 0.5).float()
            correct += (preds.squeeze() == y).sum().item()
            total += y.size(0)
    return correct / total if total > 0 else 0


input_dim = 58
output_dim = 1
hd_dims = [256]


def train(dataloader, eval_dataloader):
    model = Model4qss(input_dim, hd_dims, output_dim)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    print(hd_dims)

    max_epoch = 1000
    save_every = 100
    print_every = 20

    from datetime import datetime
    import os

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = '_'.join(str(dim) for dim in hd_dims)
    dir_path = f'exp/model{current_time}_layer'+name
    if not os.path.exists(dir_path):
        os.mkdir(dir_path)

    for epoch in range(max_epoch):
        model.train()
        train_loss = 0

        for data, y in dataloader:
            data, y = data.to(device), y.to(device)
            x, loss = model(data, y)
            # cross entropy loss
            # loss = nn.BCELoss()(x.squeeze(), y)
            train_loss += loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % print_every == 0:
            train_loss = train_loss/len(dataloader)
            print(f"Epoch{epoch + 1}: train_loss = {train_loss}")
        model.eval()
        
        if (epoch + 1) % save_every == 0:
            eval_acc = eval_classifier(model, eval_dataloader)
            print(f"Epoch {epoch + 1}, Eval Accuracy: {eval_acc:.4f}")
            torch.save(model.state_dict(), os.path.join(dir_path, f'qss_models{epoch+1}_train_loss{train_loss}'))

# train(dataloader, eval_dataloader)