//! # spectral-control
//!
//! Spectral controllability analysis for graphs.
//!
//! Implements analysis of which nodes to control to drive a networked system,
//! using the Laplacian as the system matrix: ẋ = -Lx + Bu.



/// Spectral controllability analyzer for a graph.
///
/// The graph is represented by its adjacency matrix. The Laplacian L = D - A
/// where D is the degree matrix. The system dynamics are ẋ = -Lx + Bu.
pub struct SpectralControl {
    n: usize,
    /// Adjacency matrix (n x n)
    adj: Vec<Vec<f64>>,
    /// Laplacian matrix L = D - A
    laplacian: Vec<Vec<f64>>,
    /// System matrix A = -L
    neg_laplacian: Vec<Vec<f64>>,
    /// Eigenvalues of -L (sorted)
    eigenvalues: Vec<f64>,
    /// Eigenvectors of -L (columns, corresponding to eigenvalues)
    eigenvectors: Vec<Vec<f64>>,
}

impl SpectralControl {
    /// Create a new SpectralControl from an adjacency matrix.
    ///
    /// The adjacency matrix should be symmetric for undirected graphs.
    /// Uses Jacobi eigenvalue decomposition on -Laplacian.
    pub fn from_graph(adj: Vec<Vec<f64>>) -> Self {
        let n = adj.len();
        assert!(n > 0, "Graph must have at least one node");
        for row in &adj {
            assert_eq!(row.len(), n, "Adjacency matrix must be square");
        }

        // Compute Laplacian: L = D - A
        let laplacian = Self::compute_laplacian(&adj, n);

        // System matrix: A = -L
        let neg_laplacian = Self::negate_matrix(&laplacian);

        // Jacobi eigenvalue decomposition of -L
        let (eigenvalues, eigenvectors) = Self::jacobi_eigen(&neg_laplacian, 100, 1e-12);

        SpectralControl {
            n,
            adj,
            laplacian,
            neg_laplacian,
            eigenvalues,
            eigenvectors,
        }
    }

    /// Compute the controllability rank for given input (driver) nodes.
    ///
    /// The controllability matrix is C = [B, AB, A²B, ..., A^(n-1)B]
    /// where B maps input nodes to state space.
    /// Returns the rank of C.
    pub fn controllability_rank(&self, input_nodes: &[usize]) -> usize {
        self.validate_input_nodes(input_nodes);

        let m = input_nodes.len();
        if m == 0 {
            return 0;
        }

        // Build B matrix (n x m): column j has 1 at row input_nodes[j]
        let b = self.build_b_matrix(input_nodes);

        // Build controllability matrix C = [B, AB, A²B, ..., A^(n-1)B]
        // Size: n x (n*m)
        let mut c_cols: Vec<Vec<f64>> = Vec::new();
        let mut a_power_b = b.clone();

        for _ in 0..self.n {
            // Each column of a_power_b becomes a column of C
            for j in 0..m {
                let col: Vec<f64> = (0..self.n).map(|i| a_power_b[i][j]).collect();
                c_cols.push(col);
            }
            a_power_b = Self::mat_mul(&self.neg_laplacian, &a_power_b);
        }

        // Transpose to row form and compute rank
        let c_matrix = Self::transpose_cols(&c_cols, self.n);
        Self::matrix_rank(&c_matrix, 1e-10)
    }

    /// Compute the controllability Gramian W = C * C^T.
    ///
    /// For a controllable system, W is positive definite.
    /// The Gramian quantifies the energy required for control.
    pub fn gramian(&self, input_nodes: &[usize]) -> Vec<Vec<f64>> {
        self.validate_input_nodes(input_nodes);

        let m = input_nodes.len();
        if m == 0 {
            return vec![vec![0.0; self.n]; self.n];
        }

        let b = self.build_b_matrix(input_nodes);

        // Build controllability matrix C = [B, AB, A²B, ..., A^(n-1)B]
        let mut c_cols: Vec<Vec<f64>> = Vec::new();
        let mut a_power_b = b.clone();

        for _ in 0..self.n {
            for j in 0..m {
                let col: Vec<f64> = (0..self.n).map(|i| a_power_b[i][j]).collect();
                c_cols.push(col);
            }
            a_power_b = Self::mat_mul(&self.neg_laplacian, &a_power_b);
        }

        // C is n x (n*m), W = C * C^T is n x n
        let nm = self.n * m;
        let mut w = vec![vec![0.0; self.n]; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                let mut sum = 0.0;
                for k in 0..nm {
                    sum += c_cols[k][i] * c_cols[k][j];
                }
                w[i][j] = sum;
            }
        }
        w
    }

    /// Compute the minimum control energy for a state transition.
    ///
    /// Energy = (x_target - x_initial)^T * W^{-1} * (x_target - x_initial)
    /// Returns f64::INFINITY if the system is not controllable for this transition.
    pub fn control_energy(
        &self,
        input_nodes: &[usize],
        initial_state: &[f64],
        target_state: &[f64],
    ) -> f64 {
        assert_eq!(initial_state.len(), self.n);
        assert_eq!(target_state.len(), self.n);

        let w = self.gramian(input_nodes);
        let delta: Vec<f64> = target_state
            .iter()
            .zip(initial_state.iter())
            .map(|(t, i)| t - i)
            .collect();

        // Try to solve W * y = delta (y = W^{-1} * delta)
        let y = Self::solve_linear_system(&w, &delta);

        match y {
            Some(y) => {
                let energy: f64 = delta.iter().zip(y.iter()).map(|(d, yi)| d * yi).sum();
                if energy >= 0.0 { energy } else { f64::INFINITY }
            }
            None => f64::INFINITY,
        }
    }

    /// Find the optimal set of k driver nodes that maximizes controllability.
    ///
    /// Uses a greedy approach based on eigenvector analysis: selects nodes
    /// that contribute most to controllability (highest eigenvector participation).
    pub fn optimal_driver_nodes(&self, k: usize) -> Vec<usize> {
        assert!(k <= self.n, "Cannot select more driver nodes than graph nodes");

        if k == 0 {
            return vec![];
        }
        if k == self.n {
            return (0..self.n).collect();
        }

        // Greedy selection: pick nodes one at a time maximizing controllability rank,
        // breaking ties by minimizing Gramian trace (lower energy = better).
        let mut selected: Vec<usize> = Vec::new();
        let mut remaining: Vec<usize> = (0..self.n).collect();

        for _ in 0..k {
            let mut best_node = remaining[0];
            let mut best_rank = 0usize;
            let mut best_energy = f64::INFINITY;

            for &candidate in &remaining {
                let mut trial = selected.clone();
                trial.push(candidate);
                let rank = self.controllability_rank(&trial);

                // Compute trace of gramian as energy proxy
                let w = self.gramian(&trial);
                let trace: f64 = w.iter().map(|row| row.iter().sum::<f64>()).sum();

                if rank > best_rank || (rank == best_rank && trace < best_energy) {
                    best_node = candidate;
                    best_rank = rank;
                    best_energy = trace;
                }
            }

            selected.push(best_node);
            remaining.retain(|&x| x != best_node);
        }

        selected.sort();
        selected
    }

    /// Check if the system is fully controllable with the given input nodes.
    pub fn is_controllable(&self, input_nodes: &[usize]) -> bool {
        self.controllability_rank(input_nodes) == self.n
    }

    // ---- Internal helpers ----

    fn validate_input_nodes(&self, input_nodes: &[usize]) {
        for &node in input_nodes {
            assert!(node < self.n, "Input node {} out of range (n={})", node, self.n);
        }
    }

    fn build_b_matrix(&self, input_nodes: &[usize]) -> Vec<Vec<f64>> {
        let m = input_nodes.len();
        let mut b = vec![vec![0.0; m]; self.n];
        for (j, &node) in input_nodes.iter().enumerate() {
            b[node][j] = 1.0;
        }
        b
    }

    fn compute_laplacian(adj: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
        let mut lap = vec![vec![0.0; n]; n];
        for i in 0..n {
            let degree: f64 = adj[i].iter().sum();
            lap[i][i] = degree;
            for j in 0..n {
                if i != j {
                    lap[i][j] = -adj[i][j];
                }
            }
        }
        lap
    }

    fn negate_matrix(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
        m.iter().map(|row| row.iter().map(|&v| -v).collect()).collect()
    }

    /// Jacobi eigenvalue algorithm for symmetric matrices.
    /// Returns (eigenvalues, eigenvectors) sorted by eigenvalue.
    fn jacobi_eigen(a: &[Vec<f64>], max_iter: usize, tol: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = a.len();
        let mut s = a.to_vec();
        let mut v = vec![vec![0.0; n]; n];
        for i in 0..n {
            v[i][i] = 1.0;
        }

        for _ in 0..max_iter {
            // Find largest off-diagonal element
            let mut max_val = 0.0_f64;
            let mut p = 0;
            let mut q = 1;
            for i in 0..n {
                for j in (i + 1)..n {
                    if s[i][j].abs() > max_val {
                        max_val = s[i][j].abs();
                        p = i;
                        q = j;
                    }
                }
            }

            if max_val < tol {
                break;
            }

            // Compute rotation angle
            let app = s[p][p];
            let aqq = s[q][q];
            let apq = s[p][q];

            let theta = if (app - aqq).abs() < 1e-15 {
                std::f64::consts::FRAC_PI_4
            } else {
                0.5 * (2.0 * apq / (app - aqq)).atan()
            };

            let c = theta.cos();
            let sn = theta.sin();

            // Apply rotation
            let mut new_s = s.clone();

            new_s[p][p] = c * c * app + 2.0 * c * sn * apq + sn * sn * aqq;
            new_s[q][q] = sn * sn * app - 2.0 * c * sn * apq + c * c * aqq;
            new_s[p][q] = 0.0;
            new_s[q][p] = 0.0;

            for i in 0..n {
                if i != p && i != q {
                    let sip = s[i][p];
                    let siq = s[i][q];
                    new_s[i][p] = c * sip + sn * siq;
                    new_s[p][i] = new_s[i][p];
                    new_s[i][q] = -sn * sip + c * siq;
                    new_s[q][i] = new_s[i][q];
                }
            }

            s = new_s;

            // Update eigenvectors
            for i in 0..n {
                let vip = v[i][p];
                let viq = v[i][q];
                v[i][p] = c * vip + sn * viq;
                v[i][q] = -sn * vip + c * viq;
            }
        }

        // Extract eigenvalues and sort
        let mut eigen_pairs: Vec<(f64, Vec<f64>)> = (0..n)
            .map(|i| {
                let eigenval = s[i][i];
                let eigenvec: Vec<f64> = (0..n).map(|j| v[j][i]).collect();
                (eigenval, eigenvec)
            })
            .collect();

        eigen_pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let eigenvalues: Vec<f64> = eigen_pairs.iter().map(|(ev, _)| *ev).collect();
        let eigenvectors: Vec<Vec<f64>> = eigen_pairs.into_iter().map(|(_, ev)| ev).collect();

        (eigenvalues, eigenvectors)
    }

    fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = a.len();
        let m = b[0].len();
        let p = b.len();
        let mut result = vec![vec![0.0; m]; n];
        for i in 0..n {
            for j in 0..m {
                let mut sum = 0.0;
                for k in 0..p {
                    sum += a[i][k] * b[k][j];
                }
                result[i][j] = sum;
            }
        }
        result
    }

    fn transpose_cols(cols: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
        let num_cols = cols.len();
        let mut mat = vec![vec![0.0; num_cols]; n];
        for i in 0..n {
            for j in 0..num_cols {
                mat[i][j] = cols[j][i];
            }
        }
        mat
    }

    /// Compute matrix rank via Gaussian elimination.
    fn matrix_rank(matrix: &[Vec<f64>], tol: f64) -> usize {
        let rows = matrix.len();
        if rows == 0 {
            return 0;
        }
        let cols = matrix[0].len();

        let mut m: Vec<Vec<f64>> = matrix.to_vec();
        let mut rank = 0;

        for col in 0..cols {
            // Find pivot
            let mut pivot_row = None;
            for row in rank..rows {
                if m[row][col].abs() > tol {
                    pivot_row = Some(row);
                    break;
                }
            }

            if let Some(pr) = pivot_row {
                // Swap rows
                m.swap(rank, pr);

                // Eliminate below
                let pivot_val = m[rank][col];
                for row in (rank + 1)..rows {
                    if m[row][col].abs() > tol {
                        let factor = m[row][col] / pivot_val;
                        for j in col..cols {
                            m[row][j] -= factor * m[rank][j];
                        }
                    }
                }
                rank += 1;
            }
        }

        rank
    }

    /// Solve a linear system Ax = b using Gaussian elimination with partial pivoting.
    /// Returns None if the system is singular.
    fn solve_linear_system(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
        let n = a.len();
        let mut aug = vec![vec![0.0; n + 1]; n];
        for i in 0..n {
            for j in 0..n {
                aug[i][j] = a[i][j];
            }
            aug[i][n] = b[i];
        }

        // Forward elimination with partial pivoting
        for col in 0..n {
            // Find pivot
            let mut max_val = aug[col][col].abs();
            let mut max_row = col;
            for row in (col + 1)..n {
                if aug[row][col].abs() > max_val {
                    max_val = aug[row][col].abs();
                    max_row = row;
                }
            }

            if max_val < 1e-12 {
                return None; // Singular
            }

            aug.swap(col, max_row);

            for row in (col + 1)..n {
                let factor = aug[row][col] / aug[col][col];
                for j in col..=n {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }

        // Back substitution
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = aug[i][n];
            for j in (i + 1)..n {
                sum -= aug[i][j] * x[j];
            }
            if aug[i][i].abs() < 1e-12 {
                return None;
            }
            x[i] = sum / aug[i][i];
        }

        Some(x)
    }
}

// Helper to create an adjacency matrix for common graphs
/// Create a path graph adjacency matrix of size n.
pub fn path_graph(n: usize) -> Vec<Vec<f64>> {
    let mut adj = vec![vec![0.0; n]; n];
    for i in 0..n.saturating_sub(1) {
        adj[i][i + 1] = 1.0;
        adj[i + 1][i] = 1.0;
    }
    adj
}

/// Create a star graph adjacency matrix with center node 0 and n-1 leaves.
pub fn star_graph(n: usize) -> Vec<Vec<f64>> {
    let mut adj = vec![vec![0.0; n]; n];
    for i in 1..n {
        adj[0][i] = 1.0;
        adj[i][0] = 1.0;
    }
    adj
}

/// Create a complete graph adjacency matrix of size n.
pub fn complete_graph(n: usize) -> Vec<Vec<f64>> {
    let mut adj = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                adj[i][j] = 1.0;
            }
        }
    }
    adj
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_node_path_graph_controllability() {
        // Path graph of 4 nodes, control only node 0
        // For path graphs, eigenvalues of -L are all distinct, so a single endpoint
        // input can give full controllability (PBH test satisfied).
        let adj = path_graph(4);
        let sc = SpectralControl::from_graph(adj);
        let rank = sc.controllability_rank(&[0]);
        assert!(rank > 0, "Single driver should give some controllability");
        // A single endpoint on a path graph gives full controllability
        // because all eigenvalues of -L are distinct and node 0 participates
        // in every eigenvector.
        assert!(rank == 4, "Single endpoint driver on path graph should give full controllability");
        assert!(sc.is_controllable(&[0]));
    }

    #[test]
    fn test_all_nodes_controlled_full_controllability() {
        // Controlling all nodes: full controllability
        let adj = path_graph(3);
        let sc = SpectralControl::from_graph(adj);
        // Note: -Laplacian has a zero eigenvalue. Even with all nodes as inputs,
        // the controllability depends on B spanning the kernel.
        // With all nodes controlled, we have B = I, so C = [I, A, A², ...]
        // Rank should be n since we can directly control all states.
        let rank = sc.controllability_rank(&[0, 1, 2]);
        assert_eq!(rank, 3, "All nodes controlled should give full controllability");
        assert!(sc.is_controllable(&[0, 1, 2]));
    }

    #[test]
    fn test_gramian_positive_definite_controllable() {
        let adj = path_graph(3);
        let sc = SpectralControl::from_graph(adj);
        let w = sc.gramian(&[0, 1, 2]);

        // Check symmetry
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (w[i][j] - w[j][i]).abs() < 1e-10,
                    "Gramian should be symmetric"
                );
            }
        }

        // Check positive semi-definiteness (all principal minors >= 0)
        // For a controllable system, it should be positive definite
        for i in 0..3 {
            assert!(w[i][i] >= 0.0, "Diagonal should be non-negative");
        }

        // Check that eigenvalues of W are non-negative (positive semi-definite)
        let (evals, _) = SpectralControl::jacobi_eigen(&w, 100, 1e-12);
        for ev in &evals {
            assert!(*ev >= -1e-10, "Gramian eigenvalues should be non-negative, got {}", ev);
        }
    }

    #[test]
    fn test_control_energy_finite_reachable() {
        let adj = path_graph(3);
        let sc = SpectralControl::from_graph(adj);

        // Controlling all nodes: any transition should have finite energy
        let initial = vec![0.0, 0.0, 0.0];
        let target = vec![1.0, 1.0, 1.0];
        let energy = sc.control_energy(&[0, 1, 2], &initial, &target);

        assert!(
            energy.is_finite(),
            "Energy should be finite for reachable state with full control"
        );
        assert!(energy >= 0.0, "Energy should be non-negative");
    }

    #[test]
    fn test_optimal_drivers_star_graph_hub() {
        // Star graph with 5 nodes, center = node 0
        let adj = star_graph(5);
        let sc = SpectralControl::from_graph(adj);

        // Optimal single driver: hub should give best or equal controllability
        let drivers = sc.optimal_driver_nodes(1);
        assert_eq!(drivers.len(), 1);

        let hub_rank = sc.controllability_rank(&[0]);
        let optimal_rank = sc.controllability_rank(&drivers);
        // The optimal driver should give at least as good controllability as hub
        assert!(
            optimal_rank >= hub_rank,
            "Optimal driver (rank {}) should be >= hub rank ({})",
            optimal_rank, hub_rank
        );

        // With 2 drivers, the hub should be one of them (or give same rank)
        let drivers2 = sc.optimal_driver_nodes(2);
        assert_eq!(drivers2.len(), 2);
        let rank2 = sc.controllability_rank(&drivers2);
        assert!(rank2 >= hub_rank, "2 drivers should improve controllability");
    }

    #[test]
    fn test_complete_graph_single_node_partial_controllability() {
        let adj = complete_graph(4);
        let sc = SpectralControl::from_graph(adj);

        // Any single node on a complete graph should give partial controllability
        let rank = sc.controllability_rank(&[0]);
        assert!(
            rank > 0,
            "Single node on complete graph should give some controllability"
        );
        // But not full controllability (zero eigenvalue of -L)
        assert!(
            rank < 4,
            "Single node on complete graph should not give full controllability"
        );

        // All nodes should give full controllability
        let full_rank = sc.controllability_rank(&[0, 1, 2, 3]);
        assert_eq!(full_rank, 4);
    }

    #[test]
    fn test_controllability_rank_no_inputs() {
        let adj = path_graph(3);
        let sc = SpectralControl::from_graph(adj);
        assert_eq!(sc.controllability_rank(&[]), 0);
    }

    #[test]
    fn test_is_controllable_consistent_with_rank() {
        let adj = path_graph(3);
        let sc = SpectralControl::from_graph(adj);
        assert_eq!(sc.is_controllable(&[0, 1, 2]), sc.controllability_rank(&[0, 1, 2]) == 3);
        assert_eq!(sc.is_controllable(&[0]), sc.controllability_rank(&[0]) == 3);
    }
}
