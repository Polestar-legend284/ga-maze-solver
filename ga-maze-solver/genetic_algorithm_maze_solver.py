"""
Genetic Algorithm Maze Solver
============================
A machine learning mini-project demonstrating evolutionary computation
for pathfinding optimization.

Author: Dhruv Patil
Roll Number: 23102A0026
Course: Computer Engineering - 3rd Year
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
import random
from dataclasses import dataclass
from typing import List, Tuple
import time

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class GAConfig:
    """Configuration parameters for the Genetic Algorithm"""
    population_size: int = 200
    gene_length: int = 300  # Number of moves per creature
    mutation_rate: float = 0.02
    crossover_rate: float = 0.8
    elitism_count: int = 5  # Best individuals preserved
    tournament_size: int = 5
    max_generations: int = 100


# ============================================================================
# MAZE GENERATION
# ============================================================================

class Maze:
    """Represents a maze environment for the GA to solve"""
    
    # Direction mappings: 8 possible moves
    DIRECTIONS = [
        (0, -1),   # 0: Up
        (1, -1),   # 1: Up-Right
        (1, 0),    # 2: Right
        (1, 1),    # 3: Down-Right
        (0, 1),    # 4: Down
        (-1, 1),   # 5: Down-Left
        (-1, 0),   # 6: Left
        (-1, -1),  # 7: Up-Left
    ]
    
    def __init__(self, width: int = 25, height: int = 25):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=int)
        self.start = (1, 1)
        self.target = (width - 2, height - 2)
        
    def generate_simple(self):
        """Generate a simple maze with basic obstacles"""
        self.grid = np.zeros((self.height, self.width), dtype=int)
        
        # Border walls
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1
        
        # Internal obstacles
        for x in range(5, 20):
            self.grid[8, x] = 1
        for y in range(3, 12):
            self.grid[y, 12] = 1
        for x in range(8, 22):
            self.grid[16, x] = 1
        for y in range(12, 22):
            self.grid[y, 8] = 1
            
        # Ensure start and target are clear
        self.grid[self.start[1], self.start[0]] = 0
        self.grid[self.target[1], self.target[0]] = 0
        
        return self
    
    def generate_complex(self):
        """Generate a more challenging maze"""
        self.grid = np.zeros((self.height, self.width), dtype=int)
        
        # Border walls
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1
        
        # Complex internal structure
        for x in range(3, 15):
            self.grid[5, x] = 1
        for y in range(5, 15):
            self.grid[y, 15] = 1
        for x in range(8, 22):
            self.grid[10, x] = 1
        for y in range(2, 10):
            self.grid[y, 22] = 1
        for x in range(5, 18):
            self.grid[15, x] = 1
        for y in range(15, 23):
            self.grid[y, 5] = 1
        for x in range(10, 20):
            self.grid[20, x] = 1
        for y in range(10, 18):
            self.grid[y, 10] = 1
            
        # Create gaps for paths
        self.grid[5, 8] = 0
        self.grid[10, 18] = 0
        self.grid[15, 12] = 0
        
        # Ensure start and target are clear
        self.grid[self.start[1], self.start[0]] = 0
        self.grid[self.target[1], self.target[0]] = 0
        
        return self
    
    def is_valid_position(self, x: int, y: int) -> bool:
        """Check if a position is valid (within bounds and not a wall)"""
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        return self.grid[y, x] == 0


# ============================================================================
# INDIVIDUAL (CREATURE)
# ============================================================================

class Individual:
    """Represents a single creature with a genome of movement instructions"""
    
    def __init__(self, gene_length: int):
        self.gene_length = gene_length
        self.genes = np.random.randint(0, 8, size=gene_length)
        self.fitness = 0.0
        self.path = []
        self.reached_goal = False
        self.is_dead = False
        
    def clone(self) -> 'Individual':
        """Create a copy of this individual"""
        new_individual = Individual(self.gene_length)
        new_individual.genes = self.genes.copy()
        return new_individual
    
    def reset(self):
        """Reset for new simulation"""
        self.fitness = 0.0
        self.path = []
        self.reached_goal = False
        self.is_dead = False


# ============================================================================
# GENETIC ALGORITHM ENGINE
# ============================================================================

class GeneticAlgorithm:
    """Main GA engine implementing selection, crossover, and mutation"""
    
    def __init__(self, maze: Maze, config: GAConfig):
        self.maze = maze
        self.config = config
        self.population: List[Individual] = []
        self.generation = 0
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_individual = None
        self.total_solved = 0
        
    def initialize_population(self):
        """Create initial random population"""
        self.population = [
            Individual(self.config.gene_length) 
            for _ in range(self.config.population_size)
        ]
        self.generation = 0
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.total_solved = 0
        
    def simulate_individual(self, individual: Individual):
        """Simulate one creature's movement through the maze"""
        individual.reset()
        x, y = self.maze.start
        individual.path = [(x, y)]
        
        for gene in individual.genes:
            if individual.is_dead or individual.reached_goal:
                break
                
            dx, dy = Maze.DIRECTIONS[gene]
            new_x, new_y = x + dx, y + dy
            
            if not self.maze.is_valid_position(new_x, new_y):
                individual.is_dead = True
                break
                
            x, y = new_x, new_y
            individual.path.append((x, y))
            
            if (x, y) == self.maze.target:
                individual.reached_goal = True
                break
                
    def calculate_fitness(self, individual: Individual):
        """Calculate fitness based on distance to goal and path efficiency"""
        if not individual.path:
            individual.fitness = 0.0
            return
            
        final_pos = individual.path[-1]
        dx = self.maze.target[0] - final_pos[0]
        dy = self.maze.target[1] - final_pos[1]
        distance = np.sqrt(dx**2 + dy**2)
        max_distance = np.sqrt(self.maze.width**2 + self.maze.height**2)
        
        if individual.reached_goal:
            # Reward for reaching goal + bonus for efficiency
            efficiency_bonus = (self.config.gene_length - len(individual.path)) / self.config.gene_length
            individual.fitness = 1.0 + efficiency_bonus
        else:
            # Fitness based on proximity to goal
            individual.fitness = max(0, 1 - distance / max_distance)
            individual.fitness = individual.fitness ** 2  # Square for sharper gradient
            
    def evaluate_population(self):
        """Simulate and evaluate all individuals"""
        for individual in self.population:
            self.simulate_individual(individual)
            self.calculate_fitness(individual)
            
    def tournament_selection(self) -> Individual:
        """Select parent using tournament selection"""
        tournament = random.sample(self.population, self.config.tournament_size)
        winner = max(tournament, key=lambda x: x.fitness)
        return winner
    
    def crossover(self, parent1: Individual, parent2: Individual) -> Individual:
        """Single-point crossover between two parents"""
        child = Individual(self.config.gene_length)
        
        if random.random() < self.config.crossover_rate:
            crossover_point = random.randint(1, self.config.gene_length - 1)
            child.genes[:crossover_point] = parent1.genes[:crossover_point]
            child.genes[crossover_point:] = parent2.genes[crossover_point:]
        else:
            child.genes = parent1.genes.copy()
            
        return child
    
    def mutate(self, individual: Individual):
        """Apply random mutations to genes"""
        for i in range(len(individual.genes)):
            if random.random() < self.config.mutation_rate:
                individual.genes[i] = random.randint(0, 7)
                
    def create_next_generation(self):
        """Create new generation through selection, crossover, and mutation"""
        # Sort by fitness
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        
        # Record statistics
        best_fitness = self.population[0].fitness
        avg_fitness = np.mean([ind.fitness for ind in self.population])
        self.best_fitness_history.append(best_fitness)
        self.avg_fitness_history.append(avg_fitness)
        
        # Count solved
        solved = sum(1 for ind in self.population if ind.reached_goal)
        self.total_solved += solved
        
        # Keep best individual
        if self.best_individual is None or best_fitness > self.best_individual.fitness:
            self.best_individual = self.population[0].clone()
            self.best_individual.path = self.population[0].path.copy()
            self.best_individual.reached_goal = self.population[0].reached_goal
            
        # Create new population
        new_population = []
        
        # Elitism: preserve best individuals
        for i in range(self.config.elitism_count):
            elite = self.population[i].clone()
            new_population.append(elite)
            
        # Fill rest with offspring
        while len(new_population) < self.config.population_size:
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()
            child = self.crossover(parent1, parent2)
            self.mutate(child)
            new_population.append(child)
            
        self.population = new_population
        self.generation += 1
        
        return best_fitness, avg_fitness, solved
    
    def run(self, generations: int = None, verbose: bool = True):
        """Run the GA for specified generations"""
        if generations is None:
            generations = self.config.max_generations
            
        self.initialize_population()
        
        for gen in range(generations):
            self.evaluate_population()
            best_fit, avg_fit, solved = self.create_next_generation()
            
            if verbose and gen % 10 == 0:
                print(f"Generation {gen}: Best={best_fit:.4f}, Avg={avg_fit:.4f}, Solved={solved}")
                
            # Early stopping if solution found
            if self.best_individual and self.best_individual.reached_goal:
                if verbose:
                    print(f"\nSolution found at generation {gen}!")
                break
                
        return self.best_individual


# ============================================================================
# VISUALIZATION
# ============================================================================

class Visualizer:
    """Handles all visualization of the GA progress"""
    
    def __init__(self, ga: GeneticAlgorithm):
        self.ga = ga
        
    def plot_maze(self, ax, show_path: bool = True):
        """Plot the maze with optional best path"""
        maze = self.ga.maze
        
        # Create colormap
        cmap = ListedColormap(['#1a1a2e', '#2d3748'])
        ax.imshow(maze.grid, cmap=cmap, origin='upper')
        
        # Plot start and target
        ax.plot(maze.start[0], maze.start[1], 'o', color='#7F77DD', 
                markersize=15, label='Start')
        ax.plot(maze.target[0], maze.target[1], 'o', color='#5DCAA5', 
                markersize=15, label='Target')
        
        # Plot best path
        if show_path and self.ga.best_individual and self.ga.best_individual.path:
            path = self.ga.best_individual.path
            path_x = [p[0] for p in path]
            path_y = [p[1] for p in path]
            ax.plot(path_x, path_y, '-', color='#EF9F27', linewidth=2, 
                    alpha=0.8, label='Best Path')
            ax.plot(path_x[-1], path_y[-1], 'o', color='#EF9F27', markersize=10)
            
        ax.set_xlim(-0.5, maze.width - 0.5)
        ax.set_ylim(maze.height - 0.5, -0.5)
        ax.set_aspect('equal')
        ax.legend(loc='upper right')
        ax.set_title(f'Maze - Generation {self.ga.generation}')
        
    def plot_fitness_history(self, ax):
        """Plot fitness progression over generations"""
        generations = range(len(self.ga.best_fitness_history))
        
        ax.fill_between(generations, self.ga.avg_fitness_history, 
                       alpha=0.3, color='#7F77DD')
        ax.plot(generations, self.ga.best_fitness_history, 
               color='#5DCAA5', linewidth=2, label='Best Fitness')
        ax.plot(generations, self.ga.avg_fitness_history, 
               color='#7F77DD', linewidth=2, label='Average Fitness')
        
        ax.set_xlabel('Generation')
        ax.set_ylabel('Fitness')
        ax.set_title('Fitness Evolution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    def plot_population_distribution(self, ax):
        """Plot fitness distribution of current population"""
        fitness_values = [ind.fitness for ind in self.ga.population]
        
        ax.hist(fitness_values, bins=30, color='#7F77DD', 
               edgecolor='white', alpha=0.7)
        ax.axvline(np.mean(fitness_values), color='#5DCAA5', 
                  linestyle='--', linewidth=2, label=f'Mean: {np.mean(fitness_values):.3f}')
        
        ax.set_xlabel('Fitness')
        ax.set_ylabel('Count')
        ax.set_title('Population Fitness Distribution')
        ax.legend()
        
    def plot_genome_analysis(self, ax):
        """Analyze gene distribution in best individual"""
        if not self.ga.best_individual:
            return
            
        genes = self.ga.best_individual.genes
        direction_counts = np.bincount(genes, minlength=8)
        direction_labels = ['↑', '↗', '→', '↘', '↓', '↙', '←', '↖']
        
        bars = ax.bar(direction_labels, direction_counts, color='#5DCAA5')
        ax.set_xlabel('Direction')
        ax.set_ylabel('Frequency')
        ax.set_title('Gene Direction Distribution (Best Individual)')
        
    def create_summary_figure(self):
        """Create comprehensive summary visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('Genetic Algorithm Maze Solver - Results Summary', 
                    fontsize=16, fontweight='bold')
        
        self.plot_maze(axes[0, 0])
        self.plot_fitness_history(axes[0, 1])
        self.plot_population_distribution(axes[1, 0])
        self.plot_genome_analysis(axes[1, 1])
        
        plt.tight_layout()
        return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to run the complete GA maze solver"""
    print("=" * 60)
    print("GENETIC ALGORITHM MAZE SOLVER")
    print("=" * 60)
    print()
    
    # Configuration
    config = GAConfig(
        population_size=200,
        gene_length=300,
        mutation_rate=0.02,
        crossover_rate=0.8,
        elitism_count=5,
        tournament_size=5,
        max_generations=100
    )
    
    # Create maze
    print("Generating maze...")
    maze = Maze(25, 25).generate_simple()
    
    # Initialize GA
    print("Initializing Genetic Algorithm...")
    ga = GeneticAlgorithm(maze, config)
    
    # Run evolution
    print("\nStarting evolution...\n")
    start_time = time.time()
    best = ga.run(generations=100, verbose=True)
    elapsed = time.time() - start_time
    
    # Results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Total generations: {ga.generation}")
    print(f"Best fitness achieved: {best.fitness:.4f}")
    print(f"Goal reached: {'Yes' if best.reached_goal else 'No'}")
    print(f"Path length: {len(best.path)} steps")
    print(f"Total individuals solved: {ga.total_solved}")
    print(f"Execution time: {elapsed:.2f} seconds")
    
    # Visualize results
    print("\nGenerating visualization...")
    visualizer = Visualizer(ga)
    fig = visualizer.create_summary_figure()
    plt.savefig('ga_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResults saved to 'ga_results.png'")
    
    return ga, best


if __name__ == "__main__":
    ga, best = main()
