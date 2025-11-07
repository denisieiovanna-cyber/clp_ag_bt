# ag_with_tabu_only.py
"""
AG + Tabu Search (Tabu aplicado a cada indivíduo gerado).
Roda sobre as 47 instâncias de Ivancic e salva gráficos de convergência.
Requisitos: deap, numpy, matplotlib
"""

import random
import time
from collections import deque
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
from deap import base, creator, tools, algorithms

# -------------------------
# Configurações iniciais
# -------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Protege criação duplicada (ambiente interativo)
try:
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
except Exception:
    # se já criado, ignora
    pass

# -------------------------
# Dados: 47 instâncias (extraídas do PDF)
# -------------------------
def get_instance_data(instance_id):
    def expand(types):
        items = []
        for qty, dims in types:
            p, q, r = dims
            for _ in range(qty):
                items.append({'p': p, 'q': q, 'r': r})
        return items

    inst = {
        1:  ((20, (2,6,8)), (50, (8,4,10))),
        2:  ((20, (2,6,8)), (50, (8,4,10))),
        3:  ((45,(8,16,4)),(60,(8,8,8)),(50,(8,12,12)),(25,(12,4,4))),
        4:  ((45,(8,16,4)),(60,(8,8,8)),(50,(8,12,12)),(25,(12,4,4))),
        5:  ((45,(8,16,4)),(60,(8,8,8)),(50,(8,12,12)),(25,(12,4,4))),
        6:  ((35,(10,5,5)),(40,(5,15,10)),(28,(5,15,15)),),
        7:  ((35,(10,5,5)),(40,(5,15,10)),(28,(5,15,15)),),
        8:  ((35,(10,5,5)),(40,(5,15,10)),(28,(5,15,15)),),
        9:  ((50,(36,28,24)),(60,(40,32,20)),),
        10: ((50,(36,28,24)),(60,(40,32,20)),),
        11: ((50,(36,28,24)),(60,(40,32,20)),),
        12: ((25,(15,20,25)),(30,(10,15,10)),(40,(20,25,35)),),
        13: ((25,(15,20,25)),(30,(10,15,10)),(40,(20,25,35)),),
        14: ((25,(15,20,25)),(30,(10,15,10)),(40,(20,25,35)),),
        15: ((28,(18,10,8)),(37,(12,14,10)),(30,(6,10,8)),),
        16: ((28,(18,10,8)),(37,(12,14,10)),(30,(6,10,8)),),
        17: ((28,(18,10,8)),(37,(12,14,10)),(30,(6,10,8)),),
        18: ((15,(7,4,10)),(12,(3,5,11)),(20,(6,9,12)),),
        19: ((15,(7,4,10)),(12,(3,5,11)),(20,(6,9,12)),),
        20: ((15,(7,4,10)),(12,(3,5,11)),(20,(6,9,12)),),
        21: ((20,(6,8,11)),(17,(5,15,9)),(13,(3,13,7)),(24,(4,13,8)),(21,(10,14,11)),),
        22: ((20,(6,8,11)),(17,(5,15,9)),(13,(4,13,7)),(24,(12,13,8)),(21,(10,14,11)),),
        23: ((20,(6,8,11)),(17,(5,15,9)),(13,(4,13,7)),(24,(12,13,8)),(21,(10,14,11)),),
        24: ((18,(10,13,11)),(20,(8,9,10)),(12,(7,12,15)),(22,(14,15,11)),),
        25: ((18,(10,13,11)),(20,(8,9,10)),(12,(7,12,15)),(22,(14,15,11)),),
        26: ((18,(10,13,11)),(20,(8,9,10)),(12,(7,12,15)),(22,(14,15,11)),),
        27: ((43,(6,8,11)),(22,(5,15,9)),(30,(4,13,7)),),
        28: ((43,(6,8,11)),(22,(5,15,9)),(30,(4,13,7)),),
        29: ((30,(5,11,14)),(28,(9,12,10)),(37,(7,13,17)),(23,(10,10,8)),),
        30: ((30,(5,11,14)),(28,(9,12,10)),(37,(7,13,17)),(23,(10,10,8)),),
        31: ((30,(5,11,14)),(28,(9,12,10)),(37,(7,13,17)),(23,(10,10,8)),),
        32: ((35,(3,6,8)),(40,(5,9,4)),(15,(8,9,12)),),
        33: ((35,(3,6,8)),(40,(5,9,4)),(15,(8,9,12)),),
        34: ((35,(3,6,8)),(40,(5,9,4)),(15,(8,9,12)),),
        35: ((56,(7,8,3)),(28,(12,11,4)),),
        36: ((56,(7,8,3)),(28,(12,11,4)),),
        37: ((25,(4,8,6)),(32,(10,12,6)),(45,(14,14,8)),),
        38: ((25,(4,8,6)),(32,(10,12,6)),(45,(14,14,8)),),
        39: ((25,(4,8,6)),(32,(10,12,6)),(45,(14,14,8)),),
        40: ((25,(6,6,9)),(25,(12,10,8)),(15,(4,7,5)),(20,(7,9,11)),),
        41: ((25,(6,6,9)),(25,(12,10,8)),(15,(4,7,5)),(20,(7,9,11)),),
        42: ((35,(15,18,17)),(30,(11,14,11)),(25,(24,16,15)),),
        43: ((35,(15,18,17)),(30,(11,14,11)),(25,(24,16,15)),),
        44: ((35,(15,18,17)),(30,(11,14,11)),(25,(24,16,15)),),
        45: ((25,(21,13,11)),(20,(11,13,19)),(20,(10,14,6)),(34,(8,13,5)),),
        46: ((25,(21,13,11)),(20,(11,13,19)),(20,(10,14,6)),(34,(8,13,5)),),
        47: ((25,(21,13,11)),(20,(11,13,19)),(20,(10,14,6)),(34,(8,13,5)),),
    }

    containers_specs = {
        1:  (10,6,16), 2: (14,14,14), 3: (20,16,20), 4: (24,12,16), 5: (20,8,16),
        6:  (20,15,25), 7: (15,15,20), 8: (45,20,20), 9: (60,40,72), 10:(40,36,52),
        11: (60,52,64), 12:(35,30,20), 13:(35,35,40), 14:(35,25,40), 15:(24,20,24),
        16:(18,16,20), 17:(30,20,30), 18:(21,18,30), 19:(20,15,29), 20:(17,12,24),
        21:(17,16,20), 22:(23,18,30), 23:(15,12,30), 24:(40,22,26), 25:(30,30,30),
        26:(35,32,40), 27:(25,17,30), 28:(20,20,15), 29:(21,18,24), 30:(19,15,26),
        31:(23,20,27), 32:(30,15,18), 33:(28,25,10), 34:(20,18,10), 35:(25,21,25),
        36:(18,15,9), 37:(30,24,12), 38:(20,20,10), 39:(18,16,30), 40:(24,14,18),
        41:(15,12,20), 42:(48,70,32), 43:(57,69,44), 44:(38,71,55), 45:(40,55,38),
        46:(33,51,68), 47:(25,60,43)
    }

    if instance_id not in inst:
        return [], []

    types = inst[instance_id]
    items = expand(types)
    L, W, H = containers_specs[instance_id]
    containers = [{'L': L, 'W': W, 'H': H} for _ in range(100)]
    return items, containers

# -------------------------
# Representação, inicialização, avaliação, operadores
# -------------------------
def init_individual(container_count, items, containers):
    individual = creator.Individual()
    container_capacity = [c['L'] * c['W'] * c['H'] for c in containers]
    for item in items:
        placed = False
        for container_index in range(container_count):
            item_volume = item['p'] * item['q'] * item['r']
            if container_capacity[container_index] >= item_volume:
                c = containers[container_index]
                x = random.uniform(0, max(0, c['L'] - item['p']))
                y = random.uniform(0, max(0, c['W'] - item['q']))
                z = random.uniform(0, max(0, c['H'] - item['r']))
                individual.append({
                    'container': container_index,
                    'x': x, 'y': y, 'z': z,
                    'p': item['p'], 'q': item['q'], 'r': item['r'],
                    'lx': random.randint(0,1), 'ly': random.randint(0,1), 'lz': random.randint(0,1)
                })
                container_capacity[container_index] -= item_volume
                placed = True
                break
        if not placed:
            new_index = len(container_capacity)
            individual.append({
                'container': new_index,
                'x': 0, 'y': 0, 'z': 0,
                'p': item['p'], 'q': item['q'], 'r': item['r'],
                'lx': 0, 'ly': 0, 'lz': 0
            })
            container_capacity.append(0)
    return individual

def item_fits_in_container(item, container):
    L, W, H = container['L'], container['W'], container['H']
    return (item['x'] + item['p'] <= L and
            item['y'] + item['q'] <= W and
            item['z'] + item['r'] <= H)

def evaluate(individual, containers):
    total_containers_used = max(item['container'] for item in individual) + 1
    penalties = 0
    for item in individual:
        ci = item['container']
        if ci < len(containers):
            if not item_fits_in_container(item, containers[ci]):
                penalties += 1000
    return total_containers_used + penalties,

def mate(ind1, ind2):
    for i in range(len(ind1)):
        if random.random() < 0.5:
            ind1[i], ind2[i] = ind2[i], ind1[i]
    return ind1, ind2

def mutate(individual, containers):
    if random.random() < 0.1:
        item = random.choice(individual)
        max_container = max(i['container'] for i in individual)
        item['container'] = random.randint(0, max_container + 1)
        C = containers[0]
        item['x'] = random.uniform(0, max(0, C['L'] - item['p']))
        item['y'] = random.uniform(0, max(0, C['W'] - item['q']))
        item['z'] = random.uniform(0, max(0, C['H'] - item['r']))
    return individual,

# -------------------------
# Tabu Search (aplicada localmente sobre um indivíduo)
# -------------------------
def tabu_search(individual, containers, max_iterations=15, tabu_tenure=8, neigh_size=12):
    """
    Tabu aplicada sobre um indivíduo (refinamento local).
    Retorna um indivíduo refinado (não altera o original).
    """
    best = creator.Individual(individual[:])
    best_val = evaluate(best, containers)[0]
    current = creator.Individual(individual[:])
    current_val = best_val
    tabu = deque(maxlen=tabu_tenure)

    for it in range(max_iterations):
        neighborhood = []
        # gerar vizinhança
        for _ in range(neigh_size):
            neighbor = creator.Individual(current[:])
            # movimento: trocar contêiner de um item
            idx = random.randrange(len(neighbor))
            item = neighbor[idx]
            old_container = item['container']
            max_c = max(i['container'] for i in neighbor)
            new_container = random.randint(0, max_c + 1)
            item['container'] = new_container
            move = (idx, old_container, new_container)  # identifica moviment por índice do item
            if move not in tabu:
                neighborhood.append((neighbor, move))

        if not neighborhood:
            break

        # escolhe melhor vizinho permitido
        best_neighbor = None
        best_neighbor_val = float('inf')
        best_move = None
        for neighbor, move in neighborhood:
            val = evaluate(neighbor, containers)[0]
            if val < best_neighbor_val:
                best_neighbor = neighbor
                best_neighbor_val = val
                best_move = move

        if best_neighbor is None:
            break

        current = creator.Individual(best_neighbor[:])
        current_val = best_neighbor_val
        tabu.append(best_move)

        if current_val < best_val:
            best = creator.Individual(current[:])
            best_val = current_val

    return best

# -------------------------
# Execução de uma instância (Tabu aplicado a cada indivíduo gerado)
# -------------------------
def run_instance_with_tabu(instance_id, save_plot=True):
    items, containers = get_instance_data(instance_id)
    if not items:
        print(f"[ERR] Instância {instance_id} não encontrada.")
        return None

    # Parâmetros AG
    NPOP = 60
    NGEN = 40
    CXPB = 0.6
    MUTPB = 0.2

    # Toolbox
    toolbox = base.Toolbox()
    toolbox.register("individual", init_individual, container_count=30, items=items, containers=containers)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate, containers=containers)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("evaluate", evaluate, containers=containers)

    # inicial população
    pop = toolbox.population(n=NPOP)
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof = tools.HallOfFame(1)
    hof.update(pop)

    best_per_gen = []
    start_time = time.time()

    for gen in range(NGEN):
        # gera offspring (varAnd gera crossover+mutação)
        offspring = algorithms.varAnd(pop, toolbox, cxpb=CXPB, mutpb=MUTPB)

        # Aplicar Tabu em cada indivíduo do offspring antes de avaliação / inserção
        refined_offspring = []
        for ind in offspring:
            # aplicar tabu com parâmetros pequenos para cada indivíduo
            refined = tabu_search(ind, containers, max_iterations=8, tabu_tenure=6, neigh_size=8)
            # garante avaliação
            refined.fitness.values = evaluate(refined, containers)
            refined_offspring.append(refined)

        # Avalia/atualiza população
        pop = toolbox.select(refined_offspring, len(pop))
        # Atualiza hall of fame
        hof.update(pop)
        best_per_gen.append(hof[0].fitness.values[0])

        # opcional: print progresso por N gerações
        if (gen+1) % 10 == 0 or gen == 0:
            print(f"Inst {instance_id} | Geração {gen+1}/{NGEN} | Best so far: {hof[0].fitness.values[0]}")

    end_time = time.time()
    runtime = end_time - start_time

    # Salva gráfico de convergência
    if save_plot:
        gens = np.arange(1, len(best_per_gen)+1)
        plt.figure(figsize=(8,5))
        plt.plot(gens, best_per_gen, label='AG + Tabu')
        plt.xlabel('Geração')
        plt.ylabel('Melhor fitness (menor é melhor)')
        plt.title(f'Convergência - Instância {instance_id}')
        plt.grid(True)
        plt.legend()
        fname = f'convergence_inst{instance_id:02d}_tabu.png'
        plt.savefig(fname, dpi=200, bbox_inches='tight')
        plt.close()

    best_val = int(hof[0].fitness.values[0])
    return {
        'instance': instance_id,
        'best_value': best_val,
        'time_s': runtime,
        'convergence': best_per_gen,
        'best_individual': deepcopy(hof[0])
    }

# -------------------------
# Roda todas as 47 instâncias sequencialmente
# -------------------------
def run_all_instances(save_plots=True, instances_list=None):
    if instances_list is None:
        instances_list = list(range(1,48))
    summary = []
    total_start = time.time()
    for inst in instances_list:
        print("\n======================================")
        print(f"Rodando instância {inst} (AG + Tabu - Tabu em cada indivíduo)")
        res = run_instance_with_tabu(inst, save_plot=save_plots)
        if res is None:
            continue
        print(f"Inst {inst}: best={res['best_value']} time={res['time_s']:.1f}s")
        summary.append(res)
    total_time = time.time() - total_start
    print("\n=== RESUMO FINAL ===")
    for r in summary:
        print(f"Inst {r['instance']:02d}: best={r['best_value']} | time={r['time_s']:.1f}s")
    print(f"Tempo total (todas instâncias): {total_time:.1f}s")
    return summary

# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    # Se quiser rodar só um subconjunto (por debug), altere a lista abaixo.
    instances_to_run = list(range(1,48))
    summary = run_all_instances(save_plots=True, instances_list=instances_to_run)
