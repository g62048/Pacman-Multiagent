# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


import random, util

from game import Agent
from util import manhattanDistance


class ReflexAgent(Agent):
    """
      A reflex agent chooses an action at each choice point by examining
      its alternatives via a state evaluation function.

      The code below is provided as a guide.  You are welcome to change
      it in any way you see fit, so long as you don't touch our method
      headers.
    """

    def get_action(self, game_state):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {North, South, West, East, Stop}
        """
        # Collect legal moves and successor states
        legal_moves = game_state.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluation_function(game_state, action) for action in legal_moves]
        best_score = max(scores)
        best_indices = [index for index in range(len(scores)) if scores[index] == best_score]
        chosen_index = random.choice(best_indices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legal_moves[chosen_index]

    def evaluation_function(self, current_game_state, action):
        # Simule l'état de jeu après l'action donnée
        successor_game_state = current_game_state.generatePacmanSuccessor(action)

        # Position de Pac-Man après l'action
        new_pos = successor_game_state.getPacmanPosition()

        # Récupère les informations de l'état suivant
        new_food = successor_game_state.getFood()
        new_ghost_states = successor_game_state.getGhostStates()
        new_scared_times = [ghostState.scaredTimer for ghostState in new_ghost_states]

        # Score initial
        score = successor_game_state.getScore()

        # 1. Calcul de la distance à la nourriture
        food_list = new_food.asList()  # Convertit la grille de nourriture en liste de positions
        if food_list:
            # Plus Pac-Man est proche d'une gomme, meilleure est l'action
            min_food_distance = min([manhattanDistance(new_pos, food) for food in food_list])
            score += 10 / (min_food_distance + 1)  # Ajoute une priorité pour s'approcher des gommes

        # 2. Gestion des fantômes
        for ghost_state, scared_time in zip(new_ghost_states, new_scared_times):
            ghost_pos = ghost_state.getPosition()
            distance_to_ghost = manhattanDistance(new_pos, ghost_pos)

            if scared_time > 0:  # Fantôme effrayé
                # Bonus si Pac-Man s'approche d'un fantôme effrayé
                score += 200 / (distance_to_ghost + 1)
            elif distance_to_ghost <= 1:  # Fantôme non effrayé trop proche
                # Malus si Pac-Man est trop proche d'un fantôme dangereux
                score -= 1000

        # 3. Nombre de gommes restantes
        remaining_food = len(food_list)
        score -= 10 * remaining_food  # Pénalité si beaucoup de gommes restent

        return score


def score_evaluation_function(current_game_state):
    """
      This default evaluation function just returns the score of the state.
      The score is the same one displayed in the Pacman GUI.

      This evaluation function is meant for use with adversarial search game
      (not reflex game).
    """
    return current_game_state.getScore()

class MultiAgentSearchAgent(Agent):
    """
      This class provides some common elements to all of your
      multi-agent searchers.  Any methods defined here will be available
      to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

      You *do not* need to make any changes here, but you can if you want to
      add functionality to all your adversarial search game.  Please do not
      remove anything, however.

      Note: this is an abstract class: one that should not be instantiated.  It's
      only partially specified, and designed to be extended.  Agent (game.py)
      is another abstract class.
    """

    def __init__(self, evalFn='scoreEvaluationFunction', depth='2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):

    """
      Your minimax agent (question 2)
    """

    def get_action(self, game_state):
        """
          Returns the minimax action from the current gameState using self.depth
          and self.evaluationFunction.

          Here are some method calls that might be useful when implementing minimax.

          gameState.getLegalActions(agentIndex):
            Returns a list of legal actions for an agent
            agentIndex=0 means Pacman, ghosts are >= 1

          gameState.generateSuccessor(agentIndex, action):
            Returns the successor game state after an agent takes an action

          gameState.getNumAgents():
            Returns the total number of game in the game
        """
        "*** YOUR CODE HERE ***"

        def minimax(state, depth, agent_index):
            # Terminal states: winning, losing, or max depth reached
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            # Get legal moves for current agent
            legal_moves = state.getLegalActions(agent_index)

            # If no legal moves, evaluate current state
            if not legal_moves:
                return self.evaluationFunction(state), None

            # Initialize best score and action
            best_score = float('-inf') if agent_index == 0 else float('inf')
            best_action = None

            # For each legal move
            for action in legal_moves:
                # Generate successor state
                successor = state.generateSuccessor(agent_index, action)

                # Calculate next agent index and depth
                next_agent = (agent_index + 1) % state.getNumAgents()
                next_depth = depth + 1 if next_agent == 0 else depth

                # Recursive call
                score, _ = minimax(successor, next_depth, next_agent)

                # Update best score and action
                if agent_index == 0:  # Pacman (maximizing)
                    if score > best_score:
                        best_score = score
                        best_action = action
                else:  # Ghost (minimizing)
                    if score < best_score:
                        best_score = score
                        best_action = action

            return best_score, best_action

        # Start minimax search from Pacman's perspective (agent_index = 0)
        _, action = minimax(game_state, 0, 0)
        return action

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
      Your minimax agent with alpha-beta pruning (question 3)
    """

    def get_action(self, game_state):
        """
          Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"

        def alpha_beta(state, depth, agent_index, alpha, beta):
            # Terminal states: winning, losing, or max depth reached
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            # Get legal moves for current agent
            legal_moves = state.getLegalActions(agent_index)

            # If no legal moves, evaluate current state
            if not legal_moves:
                return self.evaluationFunction(state), None

            # Initialize values based on agent type
            if agent_index == 0:  # Pacman (maximizing)
                value = float('-inf')
                best_action = None

                # Try each action
                for action in legal_moves:
                    successor = state.generateSuccessor(agent_index, action)
                    next_agent = (agent_index + 1) % state.getNumAgents()
                    next_depth = depth + 1 if next_agent == 0 else depth

                    score, _ = alpha_beta(successor, next_depth, next_agent, alpha, beta)

                    # Update value and best action if better score found
                    if score > value:
                        value = score
                        best_action = action

                    # Beta cutoff - this branch will be worse than an already found alternative
                    if value > beta:
                        return value, best_action

                    # Update alpha with max value seen so far
                    alpha = max(alpha, value)

                return value, best_action

            else:  # Ghost (minimizing)
                value = float('inf')
                best_action = None

                # Try each action
                for action in legal_moves:
                    successor = state.generateSuccessor(agent_index, action)
                    next_agent = (agent_index + 1) % state.getNumAgents()
                    next_depth = depth + 1 if next_agent == 0 else depth

                    score, _ = alpha_beta(successor, next_depth, next_agent, alpha, beta)

                    # Update value and best action if better score found
                    if score < value:
                        value = score
                        best_action = action

                    # Alpha cutoff - this branch will be worse than an already found alternative
                    if value < alpha:
                        return value, best_action

                    # Update beta with min value seen so far
                    beta = min(beta, value)

                return value, best_action

        # Start alpha-beta search with initial values
        alpha = float('-inf')
        beta = float('inf')
        score, action = alpha_beta(game_state, 0, 0, alpha, beta)

        return action


class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def get_action(self, gameState):
        """
          Returns the expectimax action using self.depth and self.evaluationFunction

          All ghosts should be modeled as choosing uniformly at random from their
          legal moves.

          YOUR CODE HERE ***
        """

        def expectimax(state, depth, agent_index):
            # Check for terminal states
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state), None

            # Get legal moves
            legal_moves = state.getLegalActions(agent_index)
            if not legal_moves:
                return self.evaluationFunction(state), None

            # Calculate next agent and depth
            next_agent = (agent_index + 1) % state.getNumAgents()
            next_depth = depth + 1 if next_agent == 0 else depth

            # Pacman's turn (maximizing)
            if agent_index == 0:
                value = float('-inf')
                best_action = None
                for action in legal_moves:
                    successor = state.generateSuccessor(agent_index, action)
                    score, _ = expectimax(successor, next_depth, next_agent)
                    if score > value:
                        value = score
                        best_action = action
                return value, best_action

            # Ghosts' turn (expectation)
            else:
                value = 0
                for action in legal_moves:
                    successor = state.generateSuccessor(agent_index, action)
                    score, _ = expectimax(successor, next_depth, next_agent)
                    # Uniform probability for each action
                    value += score / len(legal_moves)
                return value, None

        # Start expectimax search from root
        _, action = expectimax(gameState, 0, 0)
        return action


def betterEvaluationFunction(currentGameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: Cette fonction d'évaluation prend en compte plusieurs facteurs importants:
    1. Le score actuel du jeu
    2. La distance à la nourriture la plus proche (avec une priorité plus élevée)
    3. La quantité de nourriture restante (moins = meilleur)
    4. Les distances aux fantômes selon qu'ils soient effrayés ou non
    5. La distance aux capsules Power (qui effraient les fantômes)
    6. Une pénalité pour les actions "Stop" qui favorise le mouvement

    Chaque facteur est pondéré selon son importance stratégique.
    """
    # Position actuelle de Pacman
    pacman_pos = currentGameState.getPacmanPosition()

    # Récupération des informations sur l'état du jeu
    food_grid = currentGameState.getFood()
    food_list = food_grid.asList()
    ghost_states = currentGameState.getGhostStates()
    scared_times = [ghostState.scaredTimer for ghostState in ghost_states]
    capsules = currentGameState.getCapsules()

    # Score de base
    score = currentGameState.getScore()

    # 1. Distance à la nourriture la plus proche
    if food_list:
        min_food_distance = min([manhattanDistance(pacman_pos, food) for food in food_list])
        # Plus la nourriture est proche, meilleur est le score
        score += 10.0 / (min_food_distance + 1)
    else:
        # Si toute la nourriture est mangée, c'est excellent
        score += 500

    # 2. Quantité de nourriture restante
    remaining_food = len(food_list)
    score -= 4 * remaining_food  # Pénalité pour la nourriture non mangée

    # 3. Gestion des fantômes (danger ou opportunité)
    for i, ghost_state in enumerate(ghost_states):
        ghost_pos = ghost_state.getPosition()
        distance_to_ghost = manhattanDistance(pacman_pos, ghost_pos)

        if scared_times[i] > 0:  # Fantôme effrayé = opportunité
            # Bonus si le fantôme est effrayé, plus important si proche
            # Prend aussi en compte le temps restant d'effraiement
            score += 200.0 / (distance_to_ghost + 1) * (scared_times[i] / 40.0 + 0.5)
        else:  # Fantôme normal = danger
            if distance_to_ghost < 3:  # Danger imminent
                score -= 500.0 / (distance_to_ghost + 0.1)
            elif distance_to_ghost < 5:  # Danger modéré
                score -= 100.0 / (distance_to_ghost + 0.1)

    # 4. Distance aux capsules Power (priorité pour les obtenir)
    if capsules:
        min_capsule_distance = min([manhattanDistance(pacman_pos, capsule) for capsule in capsules])
        # Bonus pour être proche des capsules
        score += 20.0 / (min_capsule_distance + 1)

    # 5. Bonus pour les zones avec beaucoup de nourriture proche
    if food_list and len(food_list) > 5:
        food_cluster_score = 0
        for food in food_list:
            nearby_food = sum(1 for f in food_list if manhattanDistance(food, f) < 3)
            if nearby_food > 1:  # Si ce point de nourriture a d'autres points proches
                food_cluster_score += nearby_food * (5.0 / (manhattanDistance(pacman_pos, food) + 1))

        score += food_cluster_score / 10.0  # Incite à aller vers les clusters de nourriture

    return score

def scoreEvaluationFunction(gameState):
    """
    This default evaluation function returns the score of the state.
    """
    return gameState.getScore()
