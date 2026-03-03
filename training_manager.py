import config
from agent import Agent
import pandas as pd


class TrainingManager:
    def __init__(self, game_manager, path_model=None):
        self.game_manager = game_manager
        self.agent = Agent(game_manager, path_model)
        self.loss_history = {
            'epoch': [],
            'avg_loss': [],
            'num_updates': [],
            'total_reward': [],
            'steps': [],
            'epsilon': []
        }
        self.direction_name = {
            config.UP: "UP",
            config.DOWN: "DOWN",
            config.LEFT: "LEFT",
            config.RIGHT: "RIGHT"
        }
        self.direction_code = {
            config.UP: 0,
            config.DOWN: 1,
            config.LEFT: 2,
            config.RIGHT: 3
        }
        self.best_score = -float('inf')

    def train_epoch(self, epoch_num):
        print(f"--- EPOCH {epoch_num + 1} ---")
        self.game_manager.reset_game()
        step_count = 0
        total_reward = 0
        episode_losses = []  # Track losses for this episode
        while self.game_manager.is_running():
            state = self.game_manager.get_state()
            action = tuple(self.agent.auto(state))
            self.game_manager.set_direction(action)
            reward = self.game_manager.update_snake(action)
            next_state = self.game_manager.get_state()
            done = not self.game_manager.is_running()
            total_reward += reward
            step_count += 1
            self.agent.memory.append((state, self.direction_code[action],
                                      reward,
                                      next_state,
                                      done))
            if len(self.agent.memory) > config.BATCH_SIZE:
                loss = self.agent.optimize_model()
                if loss is not None:
                    episode_losses.append(loss)
            if step_count > config.MAX_STEPS_PER_EPISODE:
                self.game_manager.stop()
            yield
        self.agent.update_epsilon()
        if epoch_num % config.TARGET_UPDATE == 0:
            source_state = self.agent.model.state_dict()
            self.agent.target_model.load_state_dict(source_state)
            print(f"Target network updated at epoch {epoch_num + 1}")
        if total_reward > self.best_score:
            self.best_score = total_reward
            self.agent.model.save_model('best_model.pth')
        if episode_losses:
            avg_loss = sum(episode_losses) / len(episode_losses)
            self.loss_history['epoch'].append(epoch_num)
            self.loss_history['avg_loss'].append(avg_loss)
            self.loss_history['num_updates'].append(len(episode_losses))
            self.loss_history['total_reward'].append(total_reward)
            self.loss_history['steps'].append(step_count)
            self.loss_history['epsilon'].append(self.agent.epsilon)
            print(f"Epoch {epoch_num + 1} - Avg Loss: {avg_loss:.4f}, "
                  f"Updates: {len(episode_losses)}, Reward: {total_reward}, "
                  f"Steps: {step_count}, Epsilon: {self.agent.epsilon:.4f}, "
                  f"Memory size: {len(self.agent.memory)}")
        else:
            print(f"Epoch {epoch_num + 1} - No training (memory too small), "
                  f"Reward: {total_reward}, Steps: {step_count}, "
                  f"Memory size: {len(self.agent.memory)}")

    def save_loss_history(self, path='loss_history.csv'):
        df = pd.DataFrame(self.loss_history)
        df.to_csv(path, index=False)
