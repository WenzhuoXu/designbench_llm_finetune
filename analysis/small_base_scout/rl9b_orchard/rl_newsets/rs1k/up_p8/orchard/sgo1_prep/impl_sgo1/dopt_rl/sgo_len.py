"""sgo1 length repair (sgo1L; STAGE13_LENGTH_GEMINI.md with its coordinator gate, 12-22 23:2x): constants shared by the
harness worker (Part A, the 27B's render x_T) and the trainer (Part B, the rate-following length term; Part C, the
centred think advantage). No imports beyond the standard library: imported under both Pythons.

Part A (spec 3.1, gate 2): the sentence appended, as its own last paragraph, to the system message of the messages the
27B's prompt x_T is rendered from (harness_worker op_open). The student's messages and prompt x_S are not changed.
Part B (spec 3.2-3.3, gate 3): z_0, L_max, r*, lambda_max, K_p, eta_I, I_0 of the spec's table.
"""
TEACHER_SUFFIX = ("Keep your internal reasoning concise and direct: focus on the decisive step, avoid redundant checks or "
                  "exhaustive listing, and finish your thinking well below the 8,000-token limit (around 3,000 tokens).")
Z0 = 4000            # hinge floor z_0 = L_max / 2
L_MAX = 8000         # think budget
R_STAR = 0.08        # target pooled budget rate r*
LAMBDA_MAX = 0.50    # ceiling of lambda_k and of I_k
K_P = 7.0            # proportional gain
ETA_I = 3.5          # integral gain (K_p / 2)
I_0 = 0.0            # initial integrator
POS_BINS = ((0, 2000), (2000, 4000), (4000, 6400))   # gate 5: mean Delta by think position


def lambda_step(i_prev: float, r: float) -> tuple:
    """(I_k, lambda_k) from I_{k-1} and the update's pooled budget rate r_k (spec 3.2 item 1)."""
    i_k = min(LAMBDA_MAX, max(0.0, float(i_prev) + ETA_I * (float(r) - R_STAR)))
    lam = min(LAMBDA_MAX, max(0.0, i_k + K_P * max(0.0, float(r) - R_STAR)))
    return i_k, lam


def hinge(z: int) -> float:
    """e_i of a valid row: max(0, z - z_0) / (L_max - z_0)."""
    return max(0.0, float(z) - Z0) / float(L_MAX - Z0)
