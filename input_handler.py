import pygame
import sys
import config


class InputHandler:
    def __init__(self):
        self.key_direction = {
            pygame.K_UP: config.UP,
            pygame.K_DOWN: config.DOWN,
            pygame.K_LEFT: config.LEFT,
            pygame.K_RIGHT: config.RIGHT
        }

        self.direction_name = {
            config.UP: "UP",
            config.DOWN: "DOWN",
            config.LEFT: "LEFT",
            config.RIGHT: "RIGHT"
        }

    def handle_events(self, game_manager):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                else:
                    self._handle_direction_key(event.key, game_manager)
        return True

    def _handle_direction_key(self, key, game_manager):
        if key in self.key_direction:
            direction = tuple(self.key_direction[key])
            game_manager.set_direction(direction)
            game_manager.update_snake(self.key_direction[key])
            game_manager.map.display_snake_vision()
            print(self.direction_name[self.key_direction[key]])

    def check_quit_only(self):
        for event in pygame.event.get():
            if (event.type == pygame.QUIT
                    or (event.type == pygame.KEYDOWN
                        and event.key == pygame.K_ESCAPE)):
                pygame.quit()
                sys.exit()
