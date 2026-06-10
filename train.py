import matplotlib.pyplot as plt
from IPython import display
from agent import Agent
from game import SnakeGameAI

LEARNING_RATE = 0.001
GAMMA = 0.9          
EPS_START = 1.0      
EPS_DECAY = 0.005    
EPS_MIN = 0.01       
FPS_SPEED = 60       
BOARD_W = 1920       
BOARD_H = 1080       

plt.ion()

def plot(scores, mean_scores):
    display.clear_output(wait=True)
    display.display(plt.gcf())
    plt.clf()
    plt.title('Training AI...')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Mean Score')
    plt.ylim(ymin=0)
    plt.text(len(scores)-1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores)-1, mean_scores[-1], str(mean_scores[-1]))
    plt.legend()
    plt.pause(0.1)

def train():
    agent = Agent(lr=LEARNING_RATE, gamma=GAMMA, eps_start=EPS_START, eps_decay=EPS_DECAY, eps_min=EPS_MIN)
    game = SnakeGameAI(w=BOARD_W, h=BOARD_H, fps=FPS_SPEED)
    
    record, total_score, plot_scores, plot_mean_scores = agent.load_checkpoint()
    
    print("Beginning Training...")
    
    while True:
        state_old = agent.get_state(game)
        final_move = agent.get_action(state_old)
        reward, done, score = game.play_step(final_move, agent.n_games, record, agent.epsilon)
        state_new = agent.get_state(game)

        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.save_checkpoint(record, total_score, plot_scores, plot_mean_scores)

            print(f'Game {agent.n_games} | Score: {score} | Record: {record}')

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    train()