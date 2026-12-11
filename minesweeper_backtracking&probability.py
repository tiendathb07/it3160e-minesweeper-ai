#minesweeper_backtracking
import math
import time
from collections import deque
from dataclasses import dataclass
from minesweeper import MODES, UNOPENED, FLAGGED, MinesweeperGame


# ==============================================================================
# CÁC LỚP DỮ LIỆU TRUNG GIAN (DATA MODELS)
# ==============================================================================

# Lớp dữ liệu biểu diễn một cụm liên thông gồm danh sách ô biên và các ràng buộc đi kèm
@dataclass
class Component:
    cells: list
    constraints: list


# Lớp dữ liệu đóng gói kết quả trả về sau khi chạy quay lui trên một cụm độc lập
@dataclass
class ComponentResult:
    dist: dict             # {k: số cấu hình hợp lệ dùng k quả bom}
    cell_mine_ways: dict   # {ô: {k: số cấu hình đặt bom tại ô đó khi cụm dùng k bom}}
    aborted: bool          # True nếu cụm quá lớn chạm ngưỡng max_nodes


# Lớp dữ liệu đóng gói kết quả tính xác suất toàn cục từ ProbabilityEngine
@dataclass
class ProbabilityResult:
    total_ways: int        # Tổng số bản đồ hợp lệ của cả màn chơi
    probs: dict            # {ô_biên: xác suất chứa bom}
    p_interior: float      # Xác suất chứa bom chung cho toàn bộ vùng ngoài biên
    global_safe: list      # Các ô chắc chắn 0% bom nhờ ràng buộc tổng số bom
    global_mines: list     # Các ô chắc chắn 100% bom nhờ ràng buộc tổng số bom


# ==============================================================================
# LỚP 1: SUY LUẬN LOGIC CƠ BẢN (GIAI ĐOẠN 1)
# Mục đích: Quét nhanh các ô số đã mở để tìm ra ngay các ô hiển nhiên an toàn
#           (đã đủ cờ xung quanh) hoặc hiển nhiên chứa bom (số ô chưa mở vừa khít
#           số bom thiếu), giúp thu gọn bàn cờ trước khi phải dùng đến quay lui.
# ==============================================================================
class BasicLogicSolver:
    # Hàm loại bỏ các ô đã biết chắc là có/không chứa bom
    def deduce(self, visible, get_neighbors):
        vis = visible.copy()  # Tạo bản sao cục bộ để lan truyền cờ mà không sửa trực tiếp game
        rows, cols = vis.shape
        safe_cells = []
        safe_set = set()
        mine_cells = []
        mine_set = set()

        while True:
            changed = False  # Đánh dấu xem có thêm ô nào được xác định là an toàn/chứa bom hay không
            for r in range(rows):
                for c in range(cols):
                    val = int(vis[r, c])
                    if not (1 <= val <= 8):  # Nếu ô chưa mở, bỏ qua
                        continue

                    nbrs = get_neighbors((r, c))  # Nếu không, sinh ra tất cả các ô xung quanh nó
                    flagged = 0  # Đếm sô ô đã chắc chắc là có bom
                    unopened = []  # Chứa các ô chưa được mở
                    for n in nbrs:  # Kiếm tra xem ô "hàng xóm" này đã được mở chưa, nếu chưa thì thêm vào tập unopened
                        if vis[n] == FLAGGED:
                            flagged += 1
                        elif vis[n] == UNOPENED:
                            unopened.append(n)

                    if not unopened:  # Nếu tất cả các ô "hàng xóm" đã được mở hết, tiếp tục
                        continue

                    rem = val - flagged  # Đếm số bom còn lại chưa được xác định
                    if rem == 0:  # Nếu nó bằng 0, thêm tất cả các ô hàng xóm vào tập an toàn
                        for n in unopened:
                            if n not in safe_set:
                                safe_set.add(n)
                                safe_cells.append(n)
                    elif rem == len(unopened):  # Nếu nó bằng chính số bom chưa xác định còn lại, gắn cờ cho toàn bộ các ô hàng xóm
                        for n in unopened:
                            vis[n] = FLAGGED
                            if n not in mine_set:
                                mine_set.add(n)
                                mine_cells.append(n)
                        changed = True
            if not changed:  # Nếu không còn nhận thấy sự thay đổi nào, dừng chương trình
                break

        return safe_cells, mine_cells


# ==============================================================================
# LỚP 2: XÂY DỰNG ĐỒ THỊ RÀNG BUỘC & TÁCH CỤM (GIAI ĐOẠN 2)
# Mục đích: Chuyển trạng thái bàn cờ hiện tại thành bài toán thỏa mãn ràng buộc
#           (CSP), tách các ô chưa mở thành vùng biên (frontier) và vùng ngoài biên
#           (interior), sau đó dùng BFS gom vùng biên thành các cụm độc lập.
# ==============================================================================
class ConstraintBuilder:
    def extract_constraints(self, visible, get_neighbors):
        vis = visible
        rows, cols = vis.shape
        seen = set()  # Tập chứa các tuple(unopened, remaining bombs)
        constraints = []  # List chứa các ràng buộc là các ô chưa mở và số bom còn lại

        for r in range(rows):
            for c in range(cols):
                val = int(vis[r, c])
                if not (1 <= val <= 8):  # Nếu ô chưa được mở, bỏ qua
                    continue

                nbrs = get_neighbors((r, c))
                flagged = sum(1 for n in nbrs if vis[n] == FLAGGED)  # Đếm số ô đã được gắn cờ
                unopened = frozenset(n for n in nbrs if vis[n] == UNOPENED)  # Tập hợp cố định chứa các ô hàng xóm của ô hiện tại mà chúng chưa được mở
                rem = val - flagged  # Số bom còn lại chưa xác định

                if unopened and (unopened, rem) not in seen:  # Nếu tập các ô hàng xóm còn chưa mở không rỗng và ô này chưa được ghé thăm thì...
                    seen.add((unopened, rem))  # ...thêm tuple (tập các ô hàng xóm chưa mở, số bom chưa xác định) vào tập các ô đã ghé thăm
                    constraints.append((unopened, rem))  # và thêm nó vào list các ràng buộc

        # Sắp xếp ràng buộc ngắn trước để BFS nhóm biến chặt hơn -> cắt nhánh sớm hơn
        constraints.sort(key=lambda x: len(x[0]))
        return constraints

    # Chia thành các cụm gồm các ô có chung ràng buộc
    def split_components(self, constraints):
        cell_to_cons = {}  # Từ điển tra cứu ngược, cho biết mỗi ô chưa mở tham gia vào những ràng buộc nào trong tập các ràng buộc (constraints)
        for idx, (cells, _) in enumerate(constraints):
            for cell in cells:
                cell_to_cons.setdefault(cell, []).append(idx)

        visited_cells = set()
        visited_cons = set()
        components = []

        # Loang BFS để gom từng cụm có các ô có chung ràng buộc với nhau
        for start_cell in cell_to_cons:
            if start_cell in visited_cells:
                continue

            comp_cells = []
            comp_cons = []
            q = deque([start_cell])
            visited_cells.add(start_cell)

            while q:
                u = q.popleft()
                comp_cells.append(u)
                for c_idx in cell_to_cons[u]:
                    if c_idx in visited_cons:
                        continue
                    visited_cons.add(c_idx)
                    comp_cons.append(constraints[c_idx])
                    for v in constraints[c_idx][0]:
                        if v not in visited_cells:
                            visited_cells.add(v)
                            q.append(v)

            components.append(Component(cells=comp_cells, constraints=comp_cons))
        return components


# ==============================================================================
# LỚP 3: BỘ GIẢI QUAY LUI TRÊN TỪNG CỤM (GIAI ĐOẠN 3)
# Mục đích: Duyệt đệ quy (DFS) kết hợp cắt nhánh sớm (Forward Checking) trên một
#           cụm ô biên độc lập để liệt kê mọi cấu hình bom hợp lệ theo từng mức
#           số bom k, có giới hạn số nút duyệt max_nodes để tránh treo máy.
# ==============================================================================
class BacktrackingSolver:
    def __init__(self, max_nodes_per_comp=100_000):
        self.max_nodes = max_nodes_per_comp

    def solve_component(self, component, rem_mines):
        '''
        comp_cells: Danh sách n ô biên ở trong cụm
        comp_cons: Danh sách m ràng buộc của cụm, có dạng 1 tuple (tập các ô, số bom chưa xác định)
        rem_mines: số bom chưa xác định của toàn bộ màn chơi
        '''
        comp_cells = component.cells
        comp_cons = component.constraints
        n = len(comp_cells)
        m = len(comp_cons)
        cell_idx = {c: i for i, c in enumerate(comp_cells)}

        targets = [rem for _, rem in comp_cons]
        unassigned = [len(cells) for cells, _ in comp_cons]
        assigned_mines = [0] * m

        cell_cons = [[] for _ in range(n)]
        for ci, (cells, _) in enumerate(comp_cons):
            for c in cells:
                cell_cons[cell_idx[c]].append(ci)

        comp_dist = {}
        cell_mine_ways = [{} for _ in range(n)]
        assignment = [0] * n
        nodes = 0
        aborted = False

        def dfs(i, mines_so_far):  # Trạng thái: "Đã quyết định xong các ô từ 0 đến i - 1 (đã dùng mines_so_far quả bom), bây giờ đang quyết định cho ô thứ i"
            nonlocal nodes, aborted
            if aborted or mines_so_far > rem_mines:  # Kiểm tra xem số bom đã gán hiện tại có vượt quá tổng số bom không, hoặc số node mở rộng có chạm ngưỡng không
                return

            nodes += 1
            if nodes > self.max_nodes:
                aborted = True
                return

            if i == n:  # Khi hoàn thành duyệt qua n ô của comp_cells
                comp_dist[mines_so_far] = comp_dist.get(mines_so_far, 0) + 1
                for idx, val in enumerate(assignment):
                    if val == 1:
                        d = cell_mine_ways[idx]
                        d[mines_so_far] = d.get(mines_so_far, 0) + 1
                return

            for val in (0, 1):  # Quyết định xem gán ô đang xét chứa hang không chứa bom
                assignment[i] = val
                valid = True
                for ci in cell_cons[i]:
                    assigned_mines[ci] += val
                    unassigned[ci] -= 1
                    if (
                        assigned_mines[ci] > targets[ci]
                        or assigned_mines[ci] + unassigned[ci] < targets[ci]
                    ):
                        valid = False

                if valid:
                    dfs(i + 1, mines_so_far + val)

                for ci in cell_cons[i]:
                    assigned_mines[ci] -= val
                    unassigned[ci] += 1

                if aborted:
                    break

        dfs(0, 0)
        '''comp_dict: Từ điển có dạng {k: số cách}, trong các cấu hình chứa k quả bom, có bao nhiêu cấu hình hợp lệ
        {comp_cells[i]: cell_mine_ways[i] for i in range(n)}: với mỗi key là ô cell i trong comp_cells, giá trị value của nó là 1 dict {k: số cách} - trong các cấu hình chứa k quả bom, có bao nhiêu cấu hình đặt bom tại cell i này
        aborted: True nếu bị chạm ngưỡng độ sâu tối đa, False nếu duyệt trọn vẹn'''
        return ComponentResult(
            dist=comp_dist,
            cell_mine_ways={comp_cells[i]: cell_mine_ways[i] for i in range(n)},
            aborted=aborted,
        )


# ==============================================================================
# LỚP 4: BỘ TÍNH XÁC SUẤT TOÀN CỤC BẰNG NHÂN CHẬP (GIAI ĐOẠN 4)
# Mục đích: Ghép phân phối số bom của tất cả các cụm biên cùng trọng số tổ hợp
#           của vùng ngoài biên bằng quy hoạch động (nhân chập) để tính xác suất
#           chứa bom chính xác cho từng ô và phát hiện thêm ô chắc chắn ở cuối ván.
# ==============================================================================
class ProbabilityEngine:
    def _convolve(self, d1, d2, max_m):  # Gộp 2 cụm độc lập lại với nhau để tính xem nếu đặt s = k1 + k2 quả bom trong cụm này thì có bao nhiêu cấu hình hợp lệ
        res = {}
        for k1, v1 in d1.items():  # Lấy ra lần lượt key k1 và value v1 từ cụm d1 (cụ thể là comp_dict), là số quả bom và số câu hình tương ứng với số bom được đặt
            for k2, v2 in d2.items():  # Tương tự
                s = k1 + k2  # Sau khi gộp 2 cụm, ta có s = k1 + k2 quả bom được đặt...
                if s <= max_m:
                    res[s] = res.get(s, 0) + v1 * v2  # ...và v1*v2 số cấu hình hợp lệ
        return res

    def compute(self, comp_results, interior, rem_mines):
        comp_dists = [res.dist for res in comp_results]
        comp_cell_ways = [res.cell_mine_ways for res in comp_results]

        # Coi toàn bộ tập ô ngoài biên là 1 cụm
        num_interior = len(interior)
        # Tạo từ điển (k: nCk, với k quả bom thì có nCk cách đặt bom trên toàn bộ vùng ngoài biên)
        int_dist = {
            k: math.comb(num_interior, k)
            for k in range(min(num_interior, rem_mines) + 1)  # Số bom không thể nhiều hơn số ô ngoài biên và cả số bom còn lại của cả màn chơi
        }
        all_dists = comp_dists + [int_dist]  # List chứa các từ điển của các cụm, mỗi từ điển đại diện cho 1 cụm và chứa cặp key value k: số cách

        full_dist = {0: 1}  # Khởi tạo phần tử đầu tiên cho phép nhân chập của hàm _convolve: có đúng 1 cấu hình mà không dùng đến quả bom nào
        for d in all_dists:
            full_dist = self._convolve(full_dist, d, rem_mines)

        total_ways = full_dist.get(rem_mines, 0)  # Lấy ra đúng số cách mà tổng số bom bằng đúng rem_mines vì sau bước nhân chập, ta đã gộp tất cả các cụm của màn chơi lại với nhau
        if total_ways == 0:
            return ProbabilityResult(
                total_ways=0, probs={}, p_interior=1.0, global_safe=[], global_mines=[]
            )

        # Bước tính xác suất cho từng ô biên
        probs = {}
        global_safe = []
        global_mines = []

        for i, c_ways in enumerate(comp_cell_ways):
            other = {0: 1}
            for j, d in enumerate(all_dists):
                if j != i:
                    other = self._convolve(other, d, rem_mines)  # Tính số cấu hình hợp lệ trong trường hợp cụm i đã dùng k quả bom

            for cell, mine_dict in c_ways.items():  # mine_dict của ô cell cho biết: với cấu hình cụm i dùng k quả bom, có w cách mà ô cell chứa bom
                ways_mine = sum(w * other.get(rem_mines - k, 0) for k, w in mine_dict.items())  # Đếm số cấu hình mà ô cell có chứa bom
                # Suy ra tổng số cấu hình mà ô cell có chứa bom bằng số cấu hình mà nó có chứa bom nếu dùng k quả bom trong cụm, nhân với số cấu hình hợp lệ trong trường hợp cụm đang xét đã dùng k quả bom và các cụm còn lại chỉ còn (rem_mines - k) quả
                # Sau đó, xem xét ô đó có chắc chắn có/không chứa bom không
                if ways_mine == 0:
                    global_safe.append(cell)
                elif ways_mine == total_ways:
                    global_mines.append(cell)
                probs[cell] = ways_mine / total_ways  # Xác suất ô cell chứa bom bằng số cấu hình mà nó chứa bom chia cho tổng số cấu hình hợp lệ của cả màn chơi

        # Xác suất cho vùng ngoài biên, cấu trúc tương tự vùng biên
        p_interior = 1.0
        if num_interior > 0:
            other = {0: 1}
            for d in comp_dists:
                other = self._convolve(other, d, rem_mines)
            ways_int = sum(
                math.comb(num_interior - 1, k - 1) * other.get(rem_mines - k, 0)  # Nếu đã chọn 1 ô ngoài biên cố định làm ô chứa bom, số ô chứa bom chưa xác định và số ô ngoài biên cùng giảm đi 1
                for k in range(1, min(num_interior, rem_mines) + 1)               # Suy ra số cấu hình mà ô ngoài biên đó chứa bom là tích của số cách xếp (k-1) quả bom trong các ô ngoài biên còn lại ((n-1)C(k-1)), nhân với số cấu hình của các ô biên trong trường hợp các ô ngoài biên đã chiếm k quả bom
            )
            if ways_int == 0:
                global_safe.extend(interior)
            elif ways_int == total_ways:
                global_mines.extend(interior)
            p_interior = ways_int / total_ways  # Xác suất chung cho tất cả các ô ngoài biên vì xung quanh chúng chưa có ô nào được mở

        return ProbabilityResult(
            total_ways=total_ways,
            probs=probs,
            p_interior=p_interior,
            global_safe=global_safe,
            global_mines=global_mines,
        )


# ==============================================================================
# LỚP 5: AGENT ĐIỀU PHỐI & RA QUYẾT ĐỊNH (GIAI ĐOẠN 5)
# Mục đích: Kết nối 4 lớp giải thuật trên theo thứ tự từ nhẹ đến nặng, quản lý
#           hàng đợi ô an toàn, thực hiện chiến lược đoán (ưu tiên góc/cạnh hoặc
#           dự phòng khi quá tải), và là lớp duy nhất tương tác trực tiếp với game.
# ==============================================================================
class MinesweeperAgent:
    def __init__(self, max_nodes_per_comp=100_000):
        self.basic_solver = BasicLogicSolver()
        self.constraint_builder = ConstraintBuilder()
        self.backtracking_solver = BacktrackingSolver(max_nodes_per_comp=max_nodes_per_comp)
        self.prob_engine = ProbabilityEngine()
        self.fallback_count = 0  # Đếm số lượt phải dùng dự phòng do cụm quá lớn

    def play_episode(self, game):
        game.reset()
        safe_queue = deque()

        while not game.done:
            # 1. Nước đầu tiên: mở giữa bảng để tận dụng vùng an toàn 3x3
            if game.first_click:
                game.step((game.ROW // 2, game.COL // 2))
                continue

            # 2. Ưu tiên mở các ô đã chứng minh 100% an toàn
            if safe_queue:
                cell = safe_queue.popleft()
                if game.visible[cell] == UNOPENED:
                    game.step(cell)
                continue

            # 3. Lọc nhanh các suy luận hiển nhiên trước khi quay lui
            safe_cells, mine_cells = self.basic_solver.deduce(
                game.visible, game.generator.get_neighbors
            )
            for cell in mine_cells:
                if game.visible[cell] == UNOPENED:
                    game.toggle_flag(cell)
            if safe_cells:
                safe_queue.extend(safe_cells)
                continue

            # 4. Chạy quay lui tìm ô chắc chắn hoặc ô có xác suất bom thấp nhất
            move = self._choose_by_backtracking(game, safe_queue)
            if move is not None:
                game.step(move)

        return game.won

    # Hàm điều phối các giai đoạn trên
    def _choose_by_backtracking(self, game, safe_queue):
        vis = game.visible
        # Tập các ô chưa mở
        all_unopened = {
            (r, c)
            for r in range(game.ROW)
            for c in range(game.COL)
            if vis[r, c] == UNOPENED
        }
        flagged_count = int((vis == FLAGGED).sum())  # Số ô đã được gắn cờ
        rem_mines = game.MINES - flagged_count  # Số bom chưa được xác định

        if rem_mines == 0:  # Nếu không còn bom nào chưa được xác định, tất cả các ô chưa mở còn lại an toàn
            safe_queue.extend(all_unopened)
            return None

        constraints = self.constraint_builder.extract_constraints(
            vis, game.generator.get_neighbors
        )  # Chiết xuất tập constraint (cells, remaining bombs) gồm các ô hàng xóm chưa mở của 1 ô đã mở và số bom chưa được xác định trong khu vực hàng xóm của nó
        frontier = set().union(*(cells for cells, _ in constraints)) if constraints else set()  # Tập các ô biên: là hàng xóm của ít nhất 1 ô đã được mở
        interior = all_unopened - frontier  # Tập các ô ngoài biên, không có hàng xóm nào đã được mở

        if not frontier:  # Nếu tập ô biên rỗng, chọn ngẫu nhiên 1 ô ngoài biên (vì xác suất chứa bom của chúng như nhau)
            return self._pick_best_interior(interior, game)

        components = self.constraint_builder.split_components(constraints)  # Chia nhỏ thành các cụm ô độc lập

        comp_results = []
        local_safe = []
        local_mines = []
        any_aborted = False

        # Giải quay lui từng cụm độc lập
        for component in components:
            res = self.backtracking_solver.solve_component(component, rem_mines)
            if res.aborted:
                any_aborted = True
                continue

            comp_results.append(res)

            # Kiểm tra ngay các ô chắc chắn 0% hoặc 100% trong riêng cụm này
            local_total = sum(res.dist.values())
            if local_total > 0:
                for cell, mine_dict in res.cell_mine_ways.items():
                    m_total = sum(mine_dict.values())
                    if m_total == 0:
                        local_safe.append(cell)
                    elif m_total == local_total:
                        local_mines.append(cell)

        # Áp dụng ngay mọi phát hiện chắc chắn (kể cả khi có cụm khác bị quá tải)
        for cell in local_mines:
            if game.visible[cell] == UNOPENED:
                game.toggle_flag(cell)
        if local_safe:
            safe_queue.extend(local_safe)
            return None
        if local_mines:
            return None  # Quay lại _deduce_trivial để lan truyền cờ mới cắm

        # Nếu tất cả các cụm đều giải xong -> tính xác suất chính xác toàn cục
        if not any_aborted:
            return self._decide_exact(game, comp_results, interior, rem_mines, safe_queue)

        # Dự phòng khi có cụm quá lớn vượt max_nodes
        self.fallback_count += 1
        return self._fallback_guess(constraints, interior, rem_mines, len(all_unopened), game)

    def _decide_exact(self, game, comp_results, interior, rem_mines, safe_queue):
        prob_res = self.prob_engine.compute(comp_results, interior, rem_mines)
        if prob_res.total_ways == 0:
            return next(iter(interior)) if interior else None

        for cell in prob_res.global_mines:  # Xử lý tất cả các ô có thể chắc chắn chúng có/không chứa bom
            if game.visible[cell] == UNOPENED:
                game.toggle_flag(cell)
        if prob_res.global_safe:
            safe_queue.extend(prob_res.global_safe)
            return None
        if prob_res.global_mines:
            return None

        best_frontier = min(prob_res.probs, key=prob_res.probs.get)  # Tìm ô biên có xác suất chứa bom thấp nhất
        if interior and prob_res.p_interior < prob_res.probs[best_frontier]:  # Nếu xác suất ô ngoài biên chứa bom còn thấp hơn cả giá trị nhỏ nhất của ô biên, chọn 1 ô ngoài biên
            return self._pick_best_interior(interior, game)
        return best_frontier  # Nếu không, chọn ô  nhỏ nhất trong các ô biên

    def _pick_best_interior(self, interior, game):
        # Ưu tiên góc (3 lân cận) -> cạnh (5 lân cận) -> giữa (8 lân cận)
        return min(interior, key=lambda cell: len(game.generator.get_neighbors(cell)))

    def _fallback_guess(self, constraints, interior, rem_mines, total_unopened, game):
        scores = {}
        for cells, rem in constraints:
            local_p = rem / len(cells)
            for c in cells:
                scores[c] = max(scores.get(c, 0.0), local_p)

        best_frontier = min(scores, key=scores.get)
        est_interior = rem_mines / total_unopened
        if interior and est_interior < scores[best_frontier]:
            return self._pick_best_interior(interior, game)
        return best_frontier


if __name__ == "__main__":
    for name, mode in MODES.items():
        n_games = int(input(f"Nhập số bộ giải bạn muốn test cho chế độ {name}: "))
        agent = MinesweeperAgent(max_nodes_per_comp=100_000)
        game = MinesweeperGame(mode, seed=42)

        t0 = time.perf_counter()
        wins = sum(agent.play_episode(game) for _ in range(n_games))
        dt = time.perf_counter() - t0

        print(
            f"{name:12s} | Thắng: {wins:3d}/{n_games} ({wins / n_games:5.1%}) "
            f"| TB/ván: {dt / n_games * 1000:6.1f} ms | Fallback: {agent.fallback_count}"
        )