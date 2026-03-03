import config
from map import Map


class GameManager:
    def __init__(self):
        self.map = Map(config.BOARD_SIZE)
        self.map.init_default_map()
        orientation = self.map.orientation
        self.direction = tuple([-orientation[0], -orientation[1]])
        self.running = True

    def reset_game(self):
        self.map = Map(config.BOARD_SIZE)
        self.map.init_default_map()
        orientation = self.map.orientation
        self.direction = tuple([-orientation[0], -orientation[1]])
        self.running = True

    def set_direction(self, direction):
        self.direction = direction

    def update_snake(self, direction):
        reward = self.map.move_snake(direction)
        if reward == config.REWARD_COLLISION:
            self.running = False
        return reward

    def get_state(self):
        return self.map.flatten_state()

    def is_running(self):
        return self.running

    def stop(self):
        self.running = False
