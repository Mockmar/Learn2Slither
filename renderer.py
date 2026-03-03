import pygame
import config


class Renderer:
    def __init__(self, screen):
        self.screen = screen

    def render_map(self, game_map):
        self.screen.fill(config.WHITE)
        for y in range(game_map.length + 2):
            for x in range(game_map.length + 2):
                cell = game_map.map[y][x]
                color = self._get_cell_color(cell)
                if color:
                    pygame.draw.rect(
                        self.screen,
                        color,
                        (x * config.CELL_SIZE,
                         y * config.CELL_SIZE,
                         config.CELL_SIZE,
                         config.CELL_SIZE)
                    )
        pygame.display.flip()

    def _get_cell_color(self, cell):
        color_map = {
            'W': config.GRAY,
            'H': config.HARD_BLUE,
            'S': config.SOFT_BLUE,
            'G': config.GREEN,
            'R': config.RED
        }
        return color_map.get(cell)
