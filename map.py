import random
import config
import numpy as np
from collections import deque


def init_map_with_walls(length):
    map_with_walls = [['W'] * (length + 2)]
    for _ in range(length):
        map_with_walls.append(['W'] + ['0'] * length + ['W'])
    map_with_walls.append(['W'] * (length + 2))
    return np.array(map_with_walls)


class Map:
    def __init__(self, length):
        self.length: int = length
        self.map: np.ndarray = init_map_with_walls(length)
        self.snake_head_position: np.ndarray = None
        self.snake_position: deque = deque()
        self.orientation: np.ndarray = None

    def init_default_map(self):
        self.snake_random_position(len_snake=config.SNAKE_LENGTH)
        self.apple_random_position(nb_apples=config.NB_APPLES_GREEN, color='G')
        self.apple_random_position(nb_apples=config.NB_APPLES_RED, color='R')

    def snake_random_position(self, len_snake):
        if len_snake > self.length - 1:
            raise ValueError("Snake length cannot be greater than map length")
        not_valid = True
        while not_valid:
            map = self.map.copy()
            pos = np.array((random.randint(1, self.length),
                            random.randint(1, self.length)))
            head_pos = pos.copy()
            orientation = np.array(random.choice([config.UP,
                                                  config.DOWN,
                                                  config.LEFT,
                                                  config.RIGHT]))

            if map[pos[1]][pos[0]] == '0':
                map[pos[1]][pos[0]] = 'H'
                valid = True
                snake_positions = deque([tuple(pos)])
                for _ in range(len_snake - 1):
                    pos += orientation
                    if (pos[0] < 1
                            or pos[0] > self.length
                            or pos[1] < 1
                            or pos[1] > self.length):
                        valid = False
                        break
                    if map[pos[1]][pos[0]] == '0':
                        map[pos[1]][pos[0]] = 'S'
                        snake_positions.append(tuple(pos))
                    else:
                        valid = False
                        break

                if valid and len(snake_positions) == len_snake:
                    not_valid = False
                    self.snake_head_position = head_pos
                    self.map = map
                    self.orientation = orientation
                    self.snake_position = snake_positions

    def list_coordonates(self, value):
        coordinates = []
        for y in range(self.length + 2):
            for x in range(self.length + 2):
                if self.map[y][x] == value:
                    coordinates.append((x, y))
        return coordinates

    def display(self):
        for row in self.map:
            print(''.join(row))

    def apple_random_position(self, nb_apples, color):
        for _ in range(nb_apples):
            possible_positions = self.list_coordonates('0')
            if not possible_positions:
                raise ValueError("No more space to place apples")
            pos = random.choice(possible_positions)
            self.map[pos[1]][pos[0]] = color

    def display_snake_vision(self):
        x, y = self.snake_head_position
        map = self.map
        for i in range(len(map)):
            for j in range(len(map[i])):
                if i == y or j == x:
                    print(self.map[i][j], end='')
                else:
                    print(' ', end='')
            print()

    def flatten_state(self):
        mapping = {'W': -1.0,
                   '0': 0.0,
                   'H': 0.5,
                   'S': -1.0,
                   'G': 1.0,
                   'R': -0.5}

        x, y = self.snake_head_position
        row = [mapping[cell] for cell in self.map[y]]
        col = [mapping[self.map[i][x]] for i in range(len(self.map))]
        vision = row + col
        return vision

    def move_snake(self, direction):
        head_x, head_y = self.snake_head_position
        new_head_x = head_x + direction[0]
        new_head_y = head_y + direction[1]

        # mange un mur ou lui-même
        if (new_head_x < 0 or new_head_x > self.length + 1 or
                new_head_y < 0 or new_head_y > self.length + 1 or
                self.map[new_head_y][new_head_x] in ['W', 'S']):
            return config.REWARD_COLLISION

        # mange une pomme verte
        if self.map[new_head_y][new_head_x] == 'G':
            self.map[new_head_y][new_head_x] = 'H'
            self.map[head_y][head_x] = 'S'
            self.snake_head_position = tuple((new_head_x, new_head_y))
            self.snake_position.appendleft((new_head_x, new_head_y))
            self.apple_random_position(1, 'G')
            return config.REWARD_EAT_GREEN

        # mange une pomme rouge
        if self.map[new_head_y][new_head_x] == 'R':
            self.map[new_head_y][new_head_x] = 'H'
            self.map[head_y][head_x] = 'S'
            self.snake_head_position = (new_head_x, new_head_y)
            self.snake_position.appendleft((new_head_x, new_head_y))

            for _ in range(2):
                if len(self.snake_position) > 1:
                    tail_x, tail_y = self.snake_position.pop()
                    self.map[tail_y][tail_x] = '0'
                else:
                    return config.REWARD_COLLISION
            self.apple_random_position(nb_apples=1, color='R')
            return config.REWARD_EAT_RED

        # avance normalement
        if self.map[new_head_y][new_head_x] == '0':
            self.map[new_head_y][new_head_x] = 'H'
            self.map[head_y][head_x] = 'S'
            self.snake_head_position = tuple((new_head_x, new_head_y))
            self.snake_position.appendleft((new_head_x, new_head_y))
            tail_x, tail_y = self.snake_position.pop()
            self.map[tail_y][tail_x] = '0'
            return config.REWARD_STEP

        return config.REWARD_COLLISION
