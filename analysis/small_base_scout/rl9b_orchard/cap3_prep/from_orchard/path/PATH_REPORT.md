# cap3 reset bank 3 (rule path added)

Stage i re-run on 50 problems x 3 paths (path 0 = the search's own generator; reproduces the search's stage-i mass and evaluation count on 50 of 50); wall 23 s.

| band | problems with >= 1 path entry | problems with >= 1 entry of any rule | entries path / revert / resize | path entries: rho median [IQR] | path entries: mass excess over A %, median [IQR] | path entries: inner-evaluation index, median [IQR] | cs3 seeds among path entries |
|---|---|---|---|---|---|---|---|
| b0 | 49 | 50 | 362 / 82 / 146 | 0.111 [0.0588-0.186] | 0.685 [0.31-1.4] | 6.13e+03 [3.01e+03-1.04e+04] | 2 |
| b1 | 44 | 47 | 326 / 29 / 51 | 0.393 [0.324-0.45] | 2.11 [1.02-4.1] | 2.17e+03 [980-4.7e+03] | 3 |
| b2 | 45 | 45 | 353 / 18 / 21 | 0.667 [0.593-0.779] | 3.63 [2.01-6.73] | 591 [203-1.48e+03] | 45 |

nat: 12 entries / 12 problems (unchanged).

Composition changes on the paths (retained-best updates whose installed status or material differs from the previous retained best): 5364 over all paths, inner-evaluation index median 2275.0 [IQR 927.5-4772.5] of 15,000; path 0 only: 1788, median 2263.5 [IQR 927.5-4747.5].

bank2's infeasible R_MAX draws re-evaluated (11110; key mismatches 0, mass mismatches 0): mechanism 0.0%, buckling 89.3%, yielding 93.4%, deflection 24.6%, deflection_span 0.1%; combinations buckling 585, buckling+deflection 115, buckling+yielding 6793, buckling+yielding+deflection 2409, buckling+yielding+deflection+deflection_span 10, deflection 35, mechanism+buckling+yielding+deflection+deflection_span 5, yielding 1004, yielding+deflection 154; failing members (non-mechanism draws): include a reverted member 5156, none reverted 5914; only reverted 222, some not reverted 10848.
