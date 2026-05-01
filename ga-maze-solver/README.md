# 🧬 Genetic Algorithm Maze Solver

A Python implementation of a Genetic Algorithm to find optimal paths through a maze.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Algorithm](https://img.shields.io/badge/Algorithm-Genetic-green.svg)

## 🎯 Overview

This project uses evolutionary computation to solve maze navigation problems. The algorithm evolves a population of candidate solutions (paths) over multiple generations to find an optimal or near-optimal route from start to goal.

## ✨ Features

- **Genetic Algorithm Implementation** - Selection, crossover, mutation operators
- **Configurable Parameters** - Population size, mutation rate, crossover rate
- **Visualization** - See the best path evolve over generations
- **Jupyter Notebook** - Interactive demonstration with plots

## 🧬 Algorithm Details

| Parameter | Value |
|-----------|-------|
| Chromosome | 300 genes (directions 0-7) |
| Population Size | 200 |
| Selection | Tournament (k=5) |
| Crossover | Single-point, 80% rate |
| Mutation | 2% per gene |
| Elitism | Top 5 individuals |
| Convergence | ~45 generations |

## 📊 Fitness Function

```
f(x) = (1 - distance/max_distance)² + goal_bonus
```

- Rewards proximity to goal
- Bonus for reaching the goal
- Penalizes wall collisions

## 🚀 Quick Start

### Run the Script
```bash
python genetic_algorithm_maze_solver.py
```

### Or Use the Notebook
```bash
jupyter notebook GA_Maze_Solver_Notebook.ipynb
```

## 📁 Project Structure

```
ga-maze-solver/
├── genetic_algorithm_maze_solver.py  # Main implementation
├── GA_Maze_Solver_Notebook.ipynb     # Interactive notebook
├── VIVA_PREPARATION_GUIDE.md         # Q&A guide
└── README.md
```

## 📖 How It Works

1. **Initialization** - Random population of path chromosomes
2. **Evaluation** - Calculate fitness based on distance to goal
3. **Selection** - Tournament selection picks best parents
4. **Crossover** - Single-point crossover creates offspring
5. **Mutation** - Random direction changes for diversity
6. **Elitism** - Best solutions preserved across generations
7. **Repeat** - Until convergence or max generations

## 🎓 Academic

This project was developed as part of the coursework at:
- **Institution:** Vidyalankar Institute of Technology, Mumbai
- **Department:** Computer Engineering
- **Student:** Dhruv Patil (23102A0026)

## 📄 License

MIT License - Feel free to use and modify!
