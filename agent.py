import torch
import random
import numpy as np
import os
from collections import deque
from game import Direction, Point, BLOCK_SIZE
from model import LinearQNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 1000

class Agent:
    def __init__(self, lr, gamma, eps_start, eps_decay, eps_min):
        self.n_games = 0
        self.epsilon = eps_start 
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        self.gamma = gamma       
        self.memory = deque(maxlen=MAX_MEMORY) 
        
        self.model = LinearQNet(11, 256, 3) 
        self.trainer = QTrainer(self.model, lr=lr, gamma=self.gamma)

    def get_state(self, game):
        head = game.snake[0]
        
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)
        
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            
            dir_l, dir_r, dir_u, dir_d,
            
            game.food.x < game.head.x,  
            game.food.x > game.head.x,  
            game.food.y < game.head.y,  
            game.food.y > game.head.y   
        ]
        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE) 
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = max(self.eps_min, self.epsilon - self.eps_decay)
        final_move = [0, 0, 0]
        
        if random.random() < self.epsilon:
            move = random.randint(0, 2) 
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0) 
            move = torch.argmax(prediction).item()
            final_move[move] = 1
            
        return final_move

    def save_checkpoint(self, record, total_score, plot_scores, plot_mean_scores, file_name='checkpoint.pth'):
        folder_path = './model'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        checkpoint = {
            'model_state': self.model.state_dict(),
            'optimizer_state': self.trainer.optimizer.state_dict(),
            'n_games': self.n_games,
            'epsilon': self.epsilon,
            'record': record,
            'total_score': total_score,
            'plot_scores': plot_scores,
            'plot_mean_scores': plot_mean_scores
        }
        torch.save(checkpoint, os.path.join(folder_path, file_name))

    def load_checkpoint(self, file_name='./model/checkpoint.pth'):
        if os.path.exists(file_name):
            checkpoint = torch.load(file_name)
            
            self.model.load_state_dict(checkpoint['model_state'])
            self.trainer.optimizer.load_state_dict(checkpoint['optimizer_state'])
            self.n_games = checkpoint['n_games']
            self.epsilon = checkpoint['epsilon']
            
            print(f"Successfully loaded checkpoint! Resuming from game {self.n_games}")
            return checkpoint['record'], checkpoint['total_score'], checkpoint['plot_scores'], checkpoint['plot_mean_scores']
        else:
            print("No checkpoint found. Starting from scratch...")
            return 0, 0, [], []