# Implementation Checklist - Physics-First Architecture

**Last Updated:** November 24, 2025

---

## **Phase 1: Core Architecture ✅ COMPLETE**

- [x] **Task 1:** Core contract interfaces
  - [x] `IPrimitiveAnchor` interface defined
  - [x] `IPhysicsOracle` interface defined
  - [x] `OracleQuery` dataclass created
  - [x] `OracleResponse` dataclass created
  - [x] Helper functions (Snell refraction, Jacobian)
  - [x] Contract validation utilities

- [x] **Task 2:** AnalyticCircle2D primitive
  - [x] Ray-circle intersection (quadratic formula)
  - [x] Snell's law refraction (vector form)
  - [x] Jacobian computation (Theorem 1.1)
  - [x] Total internal reflection handling
  - [x] I₁: `get_spatial_bound()` implemented
  - [x] I₂: `get_frequency_bound()` implemented
  - [x] I₃: `query_routing_analytic()` implemented
  - [x] I₄: `get_conservative_divergence_bound()` implemented
  - [x] I₅: `get_material_lipschitz()` implemented
  - [x] I₆: `validate_bounded_divergence()` implemented
  - [x] Unit tests passing

- [x] **Task 3:** AnalyticSnellOracle2D
  - [x] Oracle wraps primitive
  - [x] `query_routing()` implemented
  - [x] `get_computational_cost()` implemented
  - [x] `validate_oracle_accuracy()` implemented
  - [x] Benchmarking and statistics tracking
  - [x] Unit tests passing (0.64 μs/query)

**Phase 1 Completion Date:** November 24, 2025

---

## **Phase 2: Manifold & Training ⏳ IN PROGRESS**

### **Task 4: Manifold Discovery** (2 days)

**File:** `HegriVRU/discovery/manifold_2d.py`

- [ ] Create discovery module directory
  - [ ] `HegriVRU/discovery/__init__.py`
  - [ ] `HegriVRU/discovery/manifold_2d.py`

- [ ] Implement backward cone-trace algorithm
  - [ ] Sensor cone creation (angular spread ε)
  - [ ] Backward ray marching
  - [ ] Oracle intersection queries
  - [ ] Hit collection into M^ε
  - [ ] Importance weight extraction (δΩ from oracle)
  - [ ] Sparsity calculation

- [ ] Validation
  - [ ] Sparsity check: 0.01 < |M^ε|/|full| < 0.5
  - [ ] Oracle query count < 1M
  - [ ] Hit rate 10-20% for test scene
  - [ ] Importance weights all positive

- [ ] Unit tests
  - [ ] Test with AnalyticCircle2D + Oracle
  - [ ] Verify backward direction (sensor→scene)
  - [ ] Check manifold properties
  - [ ] Validate oracle integration

---

### **Task 5: Oracle Training Pipeline** (3 days)

**File:** `HegriVRU/training/oracle_training.py`

- [ ] Create training module directory
  - [ ] `HegriVRU/training/__init__.py`
  - [ ] `HegriVRU/training/oracle_training.py`

- [ ] Dataset generation
  - [ ] `generate_oracle_dataset()` function
  - [ ] Batch oracle queries on M^ε
  - [ ] Extract ground truth (ω', δΩ) from responses
  - [ ] Package inputs and targets
  - [ ] Include importance weights

- [ ] SIREN hologram architecture
  - [ ] Port/refactor `LightNeuralHologram` from `poc.py`
  - [ ] Input: (x, ω, λ) - positions, directions, wavelengths
  - [ ] Output: (ω', δθ) - refracted direction, divergence
  - [ ] Activation: sin(ω₀·x) with ω₀=30
  - [ ] Output heads: linear for ω', softplus for δθ

- [ ] Training loop
  - [ ] `train_hologram_from_oracle()` function
  - [ ] Importance-weighted MSE loss
  - [ ] Conservative anchor constraint loss
  - [ ] Combined loss: L_MSE + λ_anchor·L_conservative
  - [ ] PSNR monitoring (target > 50dB)
  - [ ] Training curve logging

- [ ] Validation
  - [ ] Test set held out from M^ε
  - [ ] PSNR(H_θ, ℛ) calculation
  - [ ] Conservative anchor pass rate > 99%
  - [ ] Training converges (500-1000 epochs)

- [ ] Unit tests
  - [ ] Dataset generation works
  - [ ] Hologram forward pass correct
  - [ ] Loss computation correct
  - [ ] Training improves PSNR

---

### **Task 6: Oracle Retirement** (1 day)

**File:** `HegriVRU/validation/retirement.py`

- [ ] Create validation module directory
  - [ ] `HegriVRU/validation/__init__.py`
  - [ ] `HegriVRU/validation/retirement.py`

- [ ] Retirement protocol
  - [ ] `retire_oracle()` function
  - [ ] Test set query generation
  - [ ] PSNR computation: PSNR(H_θ, ℛ)
  - [ ] Threshold check: PSNR > 50dB
  - [ ] Metrics logging
  - [ ] Oracle deletion: `del oracle`
  - [ ] Standalone verification: H_θ works without ℛ

- [ ] Validation checks
  - [ ] PSNR threshold met
  - [ ] Conservative anchor satisfied
  - [ ] No oracle references remain
  - [ ] Runtime uses only H_θ
  - [ ] Zero physics computation verified

- [ ] Unit tests
  - [ ] Retirement succeeds when PSNR high
  - [ ] Retirement fails when PSNR low
  - [ ] Oracle properly deleted
  - [ ] H_θ inference works standalone

---

## **Phase 3: 3D Extension ⏳ NOT STARTED**

### **Task 7: 3D Primitives** (2 days)

**File:** `HegriVRU/primitives/analytic_3d.py`

- [ ] AnalyticSphere3D
  - [ ] Ray-sphere intersection
  - [ ] 3D Snell's law
  - [ ] 3D Jacobian
  - [ ] 6 Covenant invariants in 3D

### **Task 8: 3D Manifold Discovery** (2 days)

**File:** `HegriVRU/discovery/manifold_3d.py`

- [ ] 3D backward cone-trace
- [ ] Spherical sensor geometry
- [ ] 3D oracle queries

### **Task 9: Production Architecture** (3 days)

**Files:** 
- `HegriVRU/models/tcnn_hologram.py`
- `HegriVRU/training/production_training.py`

- [ ] TCNN architecture (tinycudann)
- [ ] HashGrid encoding
- [ ] Multi-resolution training
- [ ] GPU optimization

---

## **Testing Strategy**

### **Unit Tests (Per Task)**
- [x] Task 1: Contract validation ✅
- [x] Task 2: Primitive routing ✅
- [x] Task 3: Oracle queries ✅
- [ ] Task 4: Manifold discovery
- [ ] Task 5: Training pipeline
- [ ] Task 6: Oracle retirement

### **Integration Tests (Per Phase)**
- [x] Phase 1: Primitive → Oracle ✅
- [ ] Phase 2: Oracle → Manifold → Training → Retirement
- [ ] Phase 3: 3D end-to-end

### **Validation Metrics**

**Phase 1:** ✅
- Contract compliance: 6/6 invariants ✅
- Primitive tests: All passing ✅
- Oracle performance: 0.64 μs/query ✅

**Phase 2:** ⏳
- Manifold sparsity: 0.01-0.1 ⏳
- Training PSNR: > 50dB ⏳
- Oracle retirement: Success ⏳

**Phase 3:** ⏳
- 3D primitive: Working ⏳
- 3D manifold: Sparse ⏳
- Production model: Trained ⏳

---

## **File Status**

### **Created Files** ✅
```
HegriVRU/
├── core/
│   ├── __init__.py              ✅
│   └── contracts.py             ✅ 533 lines
├── primitives/
│   ├── __init__.py              ✅
│   └── analytic_2d.py           ✅ 449 lines, all tests passing
└── oracles/
    ├── __init__.py              ✅
    └── analytic.py              ✅ 442 lines, all tests passing
```

### **Files to Create** ⏳
```
HegriVRU/
├── discovery/
│   ├── __init__.py              ⏳ TODO Task 4
│   └── manifold_2d.py           ⏳ TODO Task 4
├── training/
│   ├── __init__.py              ⏳ TODO Task 5
│   └── oracle_training.py       ⏳ TODO Task 5
└── validation/
    ├── __init__.py              ⏳ TODO Task 6
    └── retirement.py            ⏳ TODO Task 6
```

---

## **Documentation Status**

- [x] `STATUS_REPORT.md` - Updated with Phase 1 completion ✅
- [x] `docs/SESSION_HANDOVER.md` - Updated with completed tasks ✅
- [x] `QUICKSTART_NEXT_SESSION.md` - Created for next agent ✅
- [x] `IMPLEMENTATION_CHECKLIST.md` - This file ✅
- [ ] `docs/IMPLEMENTATION_SUMMARY.md` - Update after Phase 2 ⏳

---

## **Progress Tracking**

**Overall Progress:** 3/9 tasks (33%)

**By Phase:**
- Phase 1 (Core): 3/3 tasks ✅ **100% COMPLETE**
- Phase 2 (Training): 0/3 tasks ⏳ **0% COMPLETE**
- Phase 3 (3D): 0/3 tasks ⏳ **0% COMPLETE**

**Estimated Completion:**
- Phase 2: +6 days (Tasks 4-6)
- Phase 3: +7 days (Tasks 7-9)
- **Total remaining:** ~13 days to full 3D production system

---

## **Next Session Start Here**

1. **Review completed work:**
   ```bash
   python HegriVRU/primitives/analytic_2d.py
   python HegriVRU/oracles/analytic.py
   ```

2. **Read quick start:**
   ```bash
   cat QUICKSTART_NEXT_SESSION.md
   ```

3. **Create Task 4 files:**
   ```bash
   mkdir -p HegriVRU/discovery
   touch HegriVRU/discovery/__init__.py
   # Start implementing manifold_2d.py
   ```

4. **Reference materials:**
   - Theory: `docs/THEORY.md`
   - Architecture: `docs/PHYSICS_FIRST_ARCHITECTURE.md`
   - Oracle spec: `docs/PHYSICS_ORACLE.md`

**Good luck! 🚀**
