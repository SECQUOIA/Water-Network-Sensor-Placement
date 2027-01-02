"""The sensor placement problem as optimization models: the QUBO matrix, its dimod BQM, and the
Pyomo MIQP / QUBO models solved by Gurobi.

All formulations share the objective
``f(x) = sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j)``. The sensor budget is either an equality,
``sum_i x_i = s`` (the model documented in the README and the notebook), or an inequality,
``sum_i x_i <= s``. The MIQP states the budget as a constraint. The QUBO moves it into a penalty:
``rho * (sum_i x_i - s)^2`` for the equality, and ``rho * (sum_i x_i + B(y) - s)^2`` with binary slack
bits ``y`` for the inequality, where ``B(y) = sum_l beta_l y_l`` uses the bounded binary encoding of
``slack_coefficients``. These are the penalized problems F and G of
docs/penalty_parameter/penalty_thresholds.tex, so its thresholds on rho apply to this code.

``MIQP`` has no default budget: it used ``<= s`` while the QUBO used ``= s``, so every caller has to say
which problem it solves. ``QUBO`` and ``build_Q_matrix`` default to the equality budget they always
encoded.
"""

import operator

import dimod
import numpy as np
import pyomo.environ as pyo

EQUALITY = "equality"
INEQUALITY = "inequality"
BUDGETS = (EQUALITY, INEQUALITY)


def _check_budget(budget):
    """Raises ValueError unless budget is EQUALITY or INEQUALITY."""
    if budget not in BUDGETS:
        raise ValueError(f"budget must be {EQUALITY!r} or {INEQUALITY!r}, got {budget!r}")


def _check_s(s):
    """Returns the sensor budget s as a Python int, so NumPy integer budgets cannot wrap around.

    Args:
        s (int): The sensor budget. Any integer type, including NumPy integers, is accepted.
    Returns:
        int: s as a Python int.
    Raises:
        TypeError: If s is not an integer (for example 1.5).
        ValueError: If s is negative.
    """
    s = operator.index(s)
    if s < 0:
        raise ValueError(f"the sensor budget s must be nonnegative, got {s}")
    return s


def slack_coefficients(s):
    """Returns the coefficients beta_1, ..., beta_K of the slack bits that encode the budget sum x <= s.

    This is the bounded binary encoding of docs/penalty_parameter/penalty_thresholds.tex (equation
    (slack)): K = floor(log2 s) + 1, beta_l = 2^(l-1) for l < K, beta_K = s - 2^(K-1) + 1, and K = 0 (no
    slack bits) for s = 0. The sums B(y) = sum_l beta_l y_l over y in {0, 1}^K are exactly 0, 1, ..., s,
    which is what Theorems 8 and 9 and Corollary 10 of the note require.
    Args:
        s (int): The sensor budget, a nonnegative integer.
    Returns:
        list of int: [beta_1, ..., beta_K], empty for s = 0.
    Raises:
        TypeError: If s is not an integer.
        ValueError: If s is negative.
    Examples:
        >>> slack_coefficients(5)
        [1, 2, 2]
        >>> slack_coefficients(0)
        []
    """
    s = _check_s(s)
    if s == 0:
        return []
    K = s.bit_length()  # floor(log2 s) + 1 for s >= 1
    return [2 ** (l - 1) for l in range(1, K)] + [s - 2 ** (K - 1) + 1]


def build_Q_matrix(G, VC, EB, s, rho, *, budget=EQUALITY):
    """Builds the Q matrix for the Quadratic Unconstrained Binary Optimization (QUBO) problem based on the given graph and model.
    This function constructs the Q adjacency matrix used in QUBO formulations, incorporating vertex costs, edge weights (edge betweenness), and constraints.
    The energy x^T Q x + cQ equals f(x) + rho (sum_i x_i - s)^2 for the equality budget, and
    f(x) + rho (sum_i x_i + B(y) - s)^2 for the inequality budget, where z = (x, y) and B(y) is the slack
    encoding of slack_coefficients(s).
    Args:
        G (nx.Graph): The NetworkX graph object representing the water distribution network (WDN).
        VC (dict): Vertex cost dictionary for node costs.
        EB (dict): Edge betweenness dictionary for edge weights.
        s (int): The number of sensors to be placed.
        rho (float): The penalty parameter.
        budget (str): "equality" (default, sum x = s, the only budget before issue #10) or "inequality"
            (sum x <= s, with K = len(slack_coefficients(s)) slack bits).
    Returns:
        tuple: A tuple containing:
            - Q (np.ndarray): The Q matrix for the QUBO problem, of size n + K. Rows 0 to n - 1 are the
              nodes in the order of G.nodes(); for the inequality budget, rows n to n + K - 1 are the slack
              bits y_1, ..., y_K (K = 0 for the equality budget).
            - cQ (float): The constant term in the QUBO objective function.
    Raises:
        ValueError: If budget is not "equality" or "inequality".
    Examples:
        >>> Q, cQ = build_Q_matrix(G, VC, EB, 5, 2.0)
        >>> Q, cQ = build_Q_matrix(G, VC, EB, 5, 2.0, budget="inequality")  # 3 slack bits for s = 5
    """
    _check_budget(budget)
    # A NumPy integer budget would wrap around in b^T b (int8 at s >= 12 with rho = 2), so use a Python int.
    s = _check_s(s)
    nodes = list(G.nodes())
    vertex_cost = np.array([VC[node] for node in nodes], dtype=float)
    weight = EB
    num_nodes = len(nodes)
    slack = slack_coefficients(s) if budget == INEQUALITY else []
    num_variables = num_nodes + len(slack)
    # Coefficients of the budget row a^T z = sum_i x_i + B(y): one per node, then beta_l per slack bit.
    A = np.concatenate([np.ones(num_nodes), np.array(slack, dtype=float)]).reshape(1, num_variables)
    b = np.array([s], dtype=float)
    Q = np.zeros((num_variables, num_variables))
    Q[:num_nodes, :num_nodes] = np.diag(vertex_cost)
    total_weight = 0
    for (i, j), w in weight.items():
        if nodes.index(i) != nodes.index(j):
            Q[nodes.index(i), nodes.index(j)] += w/2
            Q[nodes.index(j), nodes.index(i)] += w/2
        Q[nodes.index(i), nodes.index(i)] -= w
        Q[nodes.index(j), nodes.index(j)] -= w
        total_weight += w
    # rho (a^T z - s)^2 = rho z^T a a^T z - 2 rho s a^T z + rho s^2, with z_k^2 = z_k on the diagonal.
    Q += rho*np.matmul(A.T,A)
    Q -= rho*2*np.diag(np.matmul(b.T,A))
    cQ = rho * np.matmul(b.T, b) + total_weight
    return Q, cQ


def QUBO_dimod(Q, beta):
    """Creates a Binary Quadratic Model (BQM) from a Q matrix and an offset.
    This function constructs a BQM, which is used for solving quadratic optimization problems using binary variables.
    It uses the `dimod` library to create the model from the Q adjacency matrix and an offset value, preparing it for use with
    optimization solvers.
    Args:
        Q (np.ndarray): The Q matrix representing the quadratic terms in the optimization problem.
        beta (float): The offset value for the BQM.
    Returns:
        dimod.BinaryQuadraticModel: The Binary Quadratic Model constructed from the Q matrix and offset.
    Examples:
        >>> Q = np.array([[1, -1], [-1, 2]])
        >>> beta = 0.5
        >>> bqm = QUBO_dimod(Q, beta)
        >>> print(bqm)
        BinaryQuadraticModel({0: 1, 1: -1}, {(0, 1): -1}, 0.5, dimod.BINARY)
    """
    bqm = dimod.BinaryQuadraticModel.from_qubo(Q, offset=beta)
    return bqm


def create_pyomo_model(G, water_consumption, VC, EB, city):
    """Initializes a Pyomo model for optimizing sensor placement in a city's Water Distribution Network (WDN).
    This function sets up a Pyomo model with nodes, edges, and associated parameters such as demand,
    vertex cost, and edge betweenness. It also defines the binary decision variables for sensor placement.
    Args:
        G (nx.Graph): A NetworkX graph object representing the water distribution network (WDN) for the city.
        water_consumption (dict): Water consumption dictionary for demand parameter.
        VC (dict): Vertex cost dictionary for node costs.
        EB (dict): Edge betweenness dictionary for edge weights.
        city (str): Name of the city (for error messages/logging).
    Returns:
        pyo.ConcreteModel: A Pyomo ConcreteModel instance with sets, parameters, and decision variables defined.
    Raises:
        ValueError: If the graph `G` is None.
    Examples:
        >>> model = create_pyomo_model(G, water_consumption, VC, EB, city)
        >>> print(model)
    """
    if G is None:
        print(f"{city} does not exist.")
        return None
    model = pyo.ConcreteModel()
    nodes = list(G.nodes())
    edges = list(G.edges())
    model.nodes = pyo.Set(initialize=nodes)
    model.edges = pyo.Set(initialize=edges, dimen=2)
    demand = water_consumption
    model.demand = pyo.Param(model.nodes, initialize=demand, mutable=True)
    model.c = pyo.Param(model.nodes, initialize=VC, mutable=True)
    model.w = pyo.Param(model.edges, initialize=EB, mutable=True)
    model.x = pyo.Var(model.nodes, within=pyo.Binary)
    return model


def MIQP(G, model_in, s, *, budget):
    """Generates a Mixed Integer Programming (MIP) model for the given sensor placement problem.
    This function defines the objective function and constraints for the MIP model, aiming to optimize
    sensor placement in the city's Water Distribution Network (WDN). The objective function minimizes
    the total cost based on vertex costs and edge betweenness, while the constraint places exactly `s`
    sensors (equality budget) or at most `s` sensors (inequality budget).
    Args:
        G (nx.Graph): A NetworkX graph object representing the water distribution network (WDN) for the city.
        model_in (pyo.ConcreteModel): A Pyomo ConcreteModel instance with sets and parameters defined.
        s (int): The number of sensors to be placed in the network.
        budget (str): "equality" (sum x = s) or "inequality" (sum x <= s). Required, with no default:
            before issue #10 this function always used "<= s" while the QUBO used "= s", so a call without
            a budget raises TypeError instead of silently picking one.
    Returns:
        pyo.ConcreteModel: The updated Pyomo model with the objective function and constraints added, or
        None if model_in is None.
    Raises:
        TypeError: If s is not an integer.
        ValueError: If budget is not "equality" or "inequality", or s is negative.
    Examples:
        >>> model = MIQP(G, model, 5, budget="equality")
        >>> print(model.obj)
    """
    _check_budget(budget)
    s = _check_s(s)
    if model_in is None:
        return None
    model = model_in.clone()
    def objective_rule_MIQP(model):
        return sum(model.c[i] * model.x[i] for i in model.nodes) + \
                sum(model.w[(i, j)] * (1 - model.x[i] - model.x[j] + model.x[i] * model.x[j]) for (i, j) in model.edges)
    model.obj = pyo.Objective(rule=objective_rule_MIQP, sense=pyo.minimize)
    def sensor_constraint_rule_MIQP(model):
        sensors = sum(model.x[i] for i in model.nodes)
        return sensors == s if budget == EQUALITY else sensors <= s
    model.sensor_constraint_MIQP = pyo.Constraint(rule=sensor_constraint_rule_MIQP)
    return model


def QUBO(G, model_in, s, rho, *, budget=EQUALITY):
    """Generates a Quadratic Unconstrained Binary Optimization (QUBO) model for the given problem.
    This function defines the objective function for the QUBO model, which aims to optimize sensor placement
    in the city's Water Distribution Network (WDN). The objective function includes terms for vertex costs,
    edge interactions, and a penalty for violating the sensor budget: rho (sum x - s)^2 for the equality
    budget, and rho (sum x + B(y) - s)^2 for the inequality budget, where the binary slack variables
    model.y[l] (l = 0, ..., K - 1) have coefficients model.slack_coefficient[l] = slack_coefficients(s)[l].
    It encodes the same energy as build_Q_matrix with the same budget.
    Args:
        G (nx.Graph): A NetworkX graph object representing the water distribution network (WDN) for the city.
        model_in (pyo.ConcreteModel): A Pyomo ConcreteModel instance with sets and parameters defined.
        s (int): The number of sensors to be placed in the network.
        rho (float): Penalty parameter for the sensor budget.
        budget (str): "equality" (default, sum x = s, the only budget before issue #10) or "inequality"
            (sum x <= s, with slack bits).
    Returns:
        pyo.ConcreteModel: The updated Pyomo model with the QUBO objective function added, or None if
        model_in is None.
    Raises:
        TypeError: If s is not an integer.
        ValueError: If budget is not "equality" or "inequality", or s is negative.
    Examples:
        >>> model = QUBO(G, model, 5, 0.1)
        >>> model = QUBO(G, model, 5, 0.1, budget="inequality")
        >>> print(model.obj)
    """
    _check_budget(budget)
    # A NumPy integer s would wrap around in (budget_row - s) ** 2, so use a Python int (as build_Q_matrix).
    s = _check_s(s)
    if model_in is None:
        return None
    model = model_in.clone()
    if budget == INEQUALITY:
        slack = slack_coefficients(s)
        model.slack_bits = pyo.Set(initialize=list(range(len(slack))))
        model.slack_coefficient = pyo.Param(model.slack_bits, initialize=dict(enumerate(slack)))
        model.y = pyo.Var(model.slack_bits, within=pyo.Binary)
    def objective_rule_QUBO(model):
        term1 = sum(model.c[i] * model.x[i] for i in model.nodes)
        term2 = sum(model.w[(i, j)] * (1 - model.x[i]) * (1 - model.x[j]) for (i, j) in model.edges)
        budget_row = sum(model.x[i] for i in model.nodes)
        if budget == INEQUALITY:
            budget_row = budget_row + sum(model.slack_coefficient[l] * model.y[l] for l in model.slack_bits)
        term3 = rho * (budget_row - s) ** 2
        return term1 + term2 + term3
    model.obj = pyo.Objective(rule=objective_rule_QUBO, sense=pyo.minimize)
    return model
