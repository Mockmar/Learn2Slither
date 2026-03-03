import pygame
import sys
import config
import argparse
from renderer import Renderer
from input_handler import InputHandler
from game_manager import GameManager
from training_manager import TrainingManager
from tqdm import tqdm
from model import Model


class SnakeGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((config.WIDTH, config.HEIGHT))
        pygame.display.set_caption("Snake Game")
        self.clock = pygame.time.Clock()
        self.game_manager = GameManager()
        self.renderer = Renderer(self.screen)
        self.input_handler = InputHandler()
        self.training_manager = TrainingManager(self.game_manager)

    def render(self):
        self.renderer.render_map(self.game_manager.map)

    def _quit_event(self):
        self.input_handler.check_quit_only()

    def _catch_events(self):
        if not self.input_handler.handle_events(self.game_manager):
            self.game_manager.stop()

    def run(self):
        while self.game_manager.is_running():
            self._catch_events()
            self.render()

        pygame.quit()
        sys.exit()

    def auto(self, path='model.pth'):
        direction_name = {
            config.UP: "UP",
            config.DOWN: "DOWN",
            config.LEFT: "LEFT",
            config.RIGHT: "RIGHT"
        }
        model = Model.load_from_file(path)
        if not model:
            return
        model.eval()
        self.training_manager.agent.model = model
        step = 0
        while self.game_manager.is_running():
            # pygame.image.save(self.screen, f"frames/frame_{step:04d}.png")
            state = self.game_manager.get_state()
            self.game_manager.map.display_snake_vision()
            action = tuple(self.training_manager.agent.auto(state,
                                                            train=False))
            self.game_manager.set_direction(action)
            self.game_manager.update_snake(action)
            print(direction_name[action])
            step += 1
            self._quit_event()
            self.render()
            self.clock.tick(config.FPS)
        score = len(self.game_manager.map.snake_position)
        print(f"Game Over, score: {score}, steps: {step}")
        pygame.quit()
        sys.exit()

    def train(self, path_model=None):
        self.training_manager = TrainingManager(self.game_manager, path_model)
        for epoch in tqdm(range(config.EPOCHS), desc="Training Epochs"):
            for _ in self.training_manager.train_epoch(epoch):
                if epoch % config.RENDER_TRAIN_EVERY == 0 and epoch > 0:
                    self.render()
                    self.clock.tick(config.FPS)
            if epoch % 10000 == 0 and epoch > 0:
                path = f'save_model/model_epoch_{epoch}.pth'
                self.training_manager.agent.model.save_model(path)
        self.training_manager.agent.model.save_model('final_model.pth')
        self.training_manager.save_loss_history('loss_history.csv')
        pygame.quit()
        sys.exit()


def main():
    parser = argparse.ArgumentParser(description='Play Snake Game')
    parser.add_argument('--train',
                        action='store_true',
                        help='Train the agent')
    parser.add_argument('--model',
                        type=str,
                        help='Path to the model file')
    parser.add_argument('--manual',
                        action='store_true',
                        help='Play manually without AI')
    parser.add_argument('--auto',
                        action='store_true',
                        help='Play with AI agent')
    args = parser.parse_args()
    path_model = args.model
    if args.train:
        game = SnakeGame()
        if path_model:
            game.train(path_model)
        game.train()
    elif args.auto:
        game = SnakeGame()
        if not path_model:
            path_model = 'best_model.pth'
        game.auto(path_model)
    elif args.manual:
        game = SnakeGame()
        game.run()


if __name__ == "__main__":
    main()
