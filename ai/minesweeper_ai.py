import random
import time
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env import minesweeper

MODES = {
    "Beginner": [9, 9, 10],
    "Intermediate": [16, 16, 40],
    "Expert": [30, 16, 99]
}

UNOPENED = -1
FLAGGED = 9
HAS_MINE = 10

class MinesweeperAIRandom:
    def __init__(self,mode):
        self.COL = mode[0]
        self.ROW = mode[1]
        self.move_mades = set()

    def choose_move(self, visible):
        unopened_cells = [
            (r, c)
            for r in range(self.ROW)
            for c in range(self.COL)
            if visible[r, c] == UNOPENED
        ]
        if not unopened_cells:
            return None
        move = random.choice(unopened_cells)
        self.move_mades.add(move)
        return move

class MinesweeperAICSP():
    def __init__(self,mode):
        self.COL = mode[0]
        self.ROW = mode[1]
        self.mines=mode[2]
        self.moves = set()
        self.flagged = set()
        self.safes = set()

    def get_neighbors(self, coord):
        r , c = coord
        result = []
        for i in [-1,0,1]:
            for j in [-1,0,1]:
                if i == 0 and j == 0:
                    continue
                nr , nc = r+i , c+j
                if 0 <= nc < self.COL and 0 <= nr < self.ROW:
                    result.append((nr,nc))
        return result

    def make_constraints(self, visible):
        constraints=[]
        no_info_cell_neighbor = set()
        for r in range(self.ROW):
            for c in range(self.COL):
                val = visible[r,c]
                if (0 <= val <= 8):
                    unknown = set()
                    flagged_cell = 0

                    for nb in self.get_neighbors((r,c)):
                        nb_val = visible[nb[0],nb[1]]
                        if nb in self.flagged or nb_val == FLAGGED:
                            flagged_cell += 1
                        elif nb not in self.safes and nb_val == UNOPENED:
                            unknown.add(nb)
                    if unknown:
                        rem_mines = val - flagged_cell
                        constraints.append((unknown,rem_mines))
                        no_info_cell_neighbor |= unknown

        return constraints, no_info_cell_neighbor

    #rut gon constraints
    def optimize_constraints(self, constraints):
        changed = True
        active = [(set(cells),count) for cells,count in constraints]

        #kiem tra neu ko co thay doi gi co nghia la da toi uu het cac constraints
        while changed:
            changed = False
            for cells , count in active:
                #loai bo tat ca cell duoc xac dinh la ko co bom trong moi constraint
                cells = {x for x in cells if x not in self.safes}

                #neu cell duoc gan co thi loai bo cell khoi constraint va count giam di 1
                for x in list(cells):
                    if x in self.flagged:
                        count-=1
                        cells.remove(x)

                #neu list cells rong sau khi loai bo cell an toan va cell co bom trong 1 constraint thi ta nhay den constraint khac
                if not cells:
                    continue

                #neu so cell con lai trong constraint bang voi so luong bom thi gan co het cho cell nay va xoa het cells khoi constraint
                if count == len(cells):
                    for x in cells:
                        if x not in self.flagged:
                            self.flagged.add(x)
                            changed=True
                    cells.clear()        

                #neu ko co bom thi chac chan nhung o nay an toan va xoa het cells khoi constraint
                elif count == 0:
                    for x in cells:
                        if x not in self.safes:
                            self.safes.add(x)
                            changed=True
                    cells.clear()

            #luu lai cac constraint co so luong cells khac rong vao active
            active = [(cells,count) for cells, count in active if cells]

            n=len(active)
            new_constraints = []
            clone_active = active.copy()
            for i in range(n):
                c1,k1 = clone_active[i]
                rm = False
                for j in range(n):
                    if (i!=j):
                        c2,k2 = clone_active[j]

                        #kiem tra xem co constraint nao la subset ko, neu phai thi xoa constraint cha va them constraint moi(VD: A+B=1, A+B+C+D=2 -> C+D=1)
                        if c2.issubset(c1):
                            rm = True
                            diff = c1 - c2
                            dk = k1 - k2
                            if diff and (diff,dk) not in clone_active and (diff,dk) not in new_constraints:
                                new_constraints.append((diff,dk))
                                changed = True

                if rm and (c1,k1) in active: active.remove((c1,k1))

            #them cac constraints moi vao cuoi list
            active.extend(new_constraints)

        cleaned = [] 
        for cells,count in active:
            #list cac cells con lai trong moi constraint chua duoc gan co hay xac dinh la an toan
            rem_cells = {x for x in cells if x not in self.safes and x not in self.flagged}

            #so bom con lai trong moi constraint
            mines_known = sum(1 for x in cells if x in self.flagged)
            if rem_cells:
                cleaned.append((rem_cells, count - mines_known))

        return cleaned

    def calculate_probabilities(self, constraints, no_info_cell_neighbor):
        if not no_info_cell_neighbor:
            return {}

        vars_list = list(no_info_cell_neighbor)
        var_to_index = {v:i for i,v in enumerate(vars_list)} #chuyển cell thành index

        indexed_constraints = [] #giữ nguyên constraint chỉ thay coord trong constraint thành index
        var_constraints = {i:[] for i in range(len(vars_list))} # mỗi key là index của cell được thêm value là index của constraint
        for idx_c , (cells,count) in enumerate(constraints):
            idxs = [var_to_index[v] for v in cells if v in var_to_index]
            if idxs:
                indexed_constraints.append((idxs,count))
                for i in idxs:
                    var_constraints[i].append(idx_c)

        visited = set()
        mines_count_per_var = [0] * len(vars_list)
        #BFS de tim cac cells co lien ket voi nhau
        for root in range(len(vars_list)):
            if root in visited:
                continue

            comp_vars = []
            comp_c_ids = set()
            stack = [root]
            visited.add(root)

            while stack:
                u = stack.pop()
                comp_vars.append(u)
                for c_id in var_constraints[u]:
                    if c_id not in comp_c_ids:
                        comp_c_ids.add(c_id)
                        for v_id in indexed_constraints[c_id][0]:
                            if v_id not in visited:
                                visited.add(v_id)
                                stack.append(v_id)

            #sau khi BFS da tim ra duoc cac cells co lien ket voi nhau
            comp_vars.sort()
            comp_constraints = [indexed_constraints[c_id] for c_id in comp_c_ids]
            local_mine_hit = [0]*len(comp_vars)
            total_sol = 0
            assignment = {}

            #kiem tra dieu kien de cut nhanh khi backtrack
            def check_if_can_cut_leaf(assignment, final_check = False):
                for id_cell,count in comp_constraints:
                    assigned_count = 0
                    unassigned_count = 0
                    for v in id_cell:
                        if v in assignment:
                            assigned_count += assignment[v]
                        else:
                            unassigned_count += 1
                    #neu sau khi da gan gia tri cho 1 vai cells ma tong nhung cells co bom trong nhung cells nay lon hon so luong bom thi cut
                    if assigned_count > count:
                        return False

                    #sau khi da gan gia tri nhung ke ca khi gan cac cells con lai la bom thi tong luong bom nho hon so luong bom da biet thi cut
                    if assigned_count + unassigned_count < count:
                        return False

                    #sau khi da gan het gia tri cho cac cells trong comp_var ma ko thoa man constraint thi cut
                    if final_check and assigned_count!=count:
                        return False
                return True

            def backtrack(position):
                nonlocal total_sol
                if not check_if_can_cut_leaf(assignment):
                    return 
                if position == len(comp_vars):
                    if check_if_can_cut_leaf(assignment,True):
                        total_sol+=1
                        for local_i, v_idx in enumerate(comp_vars):
                            if assignment[v_idx] == 1:
                                local_mine_hit[local_i] += 1
                    return 

                v_idx = comp_vars[position]
                for val in (0,1):
                    assignment[v_idx] = val
                    backtrack(position+1)
                    del assignment[v_idx]

            backtrack(0)
            if total_sol > 0:
                for local_i, v_id in enumerate(comp_vars):
                    mines_count_per_var[v_id] = local_mine_hit[local_i] / total_sol
        
        return {vars_list[i] : mines_count_per_var[i] for i in range(len(vars_list))}

    def choose_move(self,visible):
        constraints, no_info_cell_neighbor = self.make_constraints(visible)
        cleaned_constraints = self.optimize_constraints(constraints)


        safe_candidates = [cell for cell in self.safes if cell not in self.moves and visible[cell[0],cell[1]] == UNOPENED]

        if safe_candidates:
            move = random.choice(safe_candidates)
            self.moves.add(move)
            return move , "SAFE after optimize constraints"

        cells_neighbor_prob = self.calculate_probabilities(cleaned_constraints, no_info_cell_neighbor)

        zero_prob_cells = [cell for cell, prob in cells_neighbor_prob.items() if prob == 0 and cell not in self.moves]
        if zero_prob_cells:
            for cell in zero_prob_cells:
                self.safes.add(cell)
            move = random.choice(zero_prob_cells)
            self.moves.add(move)
            return move , "SAFE after backtrack"

        unopened_cell = [(r,c) for r in range (self.ROW) for c in range (self.COL) if (r,c) not in self.flagged and (r,c) not in self.moves and visible[(r,c)] == UNOPENED]
        if not unopened_cell:
            return None
        remaining_mines = max(0, self.mines - len(self.flagged))
        outside_cells = [cell for cell in unopened_cell if cell not in cells_neighbor_prob]
        default_prob = remaining_mines/len(unopened_cell)

        best_neighbor_cell = None
        best_neighbor_prob = 1.0
        if cells_neighbor_prob:
            for cell,prob in cells_neighbor_prob.items():
                if prob < best_neighbor_prob:
                    best_neighbor_prob = prob
                    best_neighbor_cell = cell

        if best_neighbor_cell != None and (not outside_cells or best_neighbor_prob <= default_prob):
            self.moves.add(best_neighbor_cell)
            return best_neighbor_cell, "choose neighbor cell with best_prob"

        move = random.choice(outside_cells)
        self.moves.add(move)
        return move, "choose random cell"


def playgame(mode, seed=1, render=True):
    environment = minesweeper.MinesweeperGame(mode, seed)
    ai = MinesweeperAICSP(mode)

    col, row = mode[0], mode[1]
    first_move = (row // 2, col // 2)
    visible, _, _, _ = environment.step(first_move)
    ai.moves.add(first_move)
    
    if render:
        environment.print_board()
        print("First move:", first_move)

    while not environment.done:
        move, reason = ai.choose_move(visible)
        if move is None:
            break

        visible, _, _, _ = environment.step(move)
        if render:
            environment.print_board()
            print(f"Move: {move} | {reason}")


    if render:
        print("Result:", "WIN!" if environment.won else "GAME OVER")
    return environment.won


if __name__ == "__main__":
    #playgame(MODES["Beginner"], seed=1, render=True)

    mode = "Beginner"
    def run(mode,attempt):
        time1 = time.time()
        wins = 0
        for s in range (attempt):
            wins += playgame(MODES[mode],s,render=False)
        time2 = time.time()
        print(f"{mode} win rate ({attempt} seeds): {wins}/{attempt} ({(wins/attempt*100):.2f}%) : {(time2-time1):.2f} s")

    run("Beginner",1000)
    run("Intermediate",1000)
    run("Expert",1000)