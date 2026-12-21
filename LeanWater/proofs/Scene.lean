import proofs.Control
/-!
# FiberWater constants and scene presets

Global constants, runtime configuration, initial interactive state, renderer
capacity and the dam-break / twin-wave presets, formalizing Sections 1, 3 and
6 of `Latex/Water.md`.
-/

namespace Water

/-! ## Global constants -/

/-- Number of water molecules (one per QNeuron). -/
def numMolecules : Nat := 100000

/-- Lattice seed. -/
def latticeSeed : Nat := 20260514

/-- Droplet diameter in Q10 (`6.5`). -/
def dropletQ10 : Nat := 6656

/-- Render frame rate. -/
def frameRate : Nat := 62

/-- Droplet texture size. -/
def dropletTextureSize : Nat := 32

/-- Training batch size. -/
def trainBatchSize : Nat := 1536

/-- Training learning rate in Q4. -/
def trainLrQ4 : Nat := 12

theorem dropletQ10_eq : dropletQ10 = 6656 := rfl

theorem droplet_texture_eq : dropletTextureSize = 32 := rfl

/-! ## Renderer capacity -/

/-- GPU batch capacity for `N` droplets plus margin. -/
def batchCapacity (N : Nat) : Nat := N + 2048

theorem batchCapacity_molecules : batchCapacity numMolecules = 102048 := by decide

theorem batchCapacity_mono {N M : Nat} (h : N ≤ M) : batchCapacity N ≤ batchCapacity M := by
  unfold batchCapacity
  omega

/-! ## Initial interactive state -/

def gravityPreset0 : Nat := 0

def smoothFps0 : Nat := 60

def smoothSimMs0 : Nat := 11

def smoothRenderMsQ10 : Nat := 3500

def statusBannerTicks0 : Nat := 240

def hudRefreshPeriod : Nat := 6

theorem hudRefreshPeriod_pos : 0 < hudRefreshPeriod := by decide

theorem initial_gravity : gravityPreset0 = 0 := rfl

theorem initial_banner_ticks : statusBannerTicks0 = 240 := rfl

/-! ## Percentage positions -/

/-- Percentage of a dimension, truncated. -/
def pctOf (p n : Nat) : Nat := p * n / 100

theorem dam_rock1_x : pctOf 58 canvasW = 928 := by decide

theorem dam_rock1_y : pctOf 78 canvasH = 702 := by decide

theorem dam_rock2_x : pctOf 78 canvasW = 1248 := by decide

theorem dam_rock2_y : pctOf 68 canvasH = 612 := by decide

theorem twin_rock_x : pctOf 50 canvasW = 800 := by decide

theorem twin_rock_y : pctOf 78 canvasH = 702 := by decide

/-! ## Preset rock radii -/

def damRock1R : Nat := 64

def damRock2R : Nat := 52

def twinRockR : Nat := 58

theorem damRock1R_bounds : 18 ≤ damRock1R ∧ damRock1R ≤ 130 := by decide

theorem damRock2R_bounds : 18 ≤ damRock2R ∧ damRock2R ≤ 130 := by decide

theorem twinRockR_bounds : 18 ≤ twinRockR ∧ twinRockR ≤ 130 := by decide

/-- Adding one rock increments the count. -/
def addRockCount (count : Nat) : Nat := count + 1

theorem addRockCount_le {count : Nat} (h : count < batchCapacity numMolecules) :
    addRockCount count ≤ batchCapacity numMolecules := by
  unfold addRockCount
  omega

end Water
