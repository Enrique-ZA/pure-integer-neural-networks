import proofs.All
import SolutionDefs
/-!
# FiberWater Solution
Twelve flagship theorems proved on top of the verification suite.
-/
namespace WaterChallenge

theorem constants_and_canvas (N : Nat) :
    canvasW = 1600 ∧ canvasH = 900 ∧ numMolecules = 100000 ∧ dropletQ10 = 6656 ∧
    latticeSeed = 20260514 ∧ frameRate = 62 ∧ dropletTextureSize = 32 ∧
    trainBatchSize = 1536 ∧ trainLrQ4 = 12 ∧ batchCapacity numMolecules = 102048 ∧
    batchCapacity N ≤ batchCapacity (N + 1) ∧ gravityPreset0 = 0 ∧ smoothFps0 = 60 ∧
    smoothSimMs0 = 11 ∧ smoothRenderMsQ10 = 3500 ∧ statusBannerTicks0 = 240 ∧
    hudRefreshPeriod = 6 ∧ placeRockRadius0 = 56 := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, Water.batchCapacity_molecules,
    Water.batchCapacity_mono (Nat.le_succ N), rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem droplet_texture_math (x y : Nat) (hx : x < texSize) (hy : y < texSize) (d2 : Int) :
    texHalf = 15872 ∧ invRQ = 64 ∧
    (-15872 ≤ dxQ x ∧ dxQ x ≤ 15872) ∧ (-15872 ≤ dyQ y ∧ dyQ y ≤ 15872) ∧
    0 ≤ d2Q x y ∧ d2Q x y ≤ (15872 : Int) * 15872 + (15872 : Int) * 15872 ∧
    (isTransparent x y = true ↔ ((qScale * qScale : Nat) : Int) ≤ d2Q x y) ∧
    0 ≤ alphaQ d2 ∧ alphaQ d2 ≤ qScale := by
  exact ⟨Water.texHalf_eq, Water.invRQ_eq, Water.dxQ_bounds x hx,
    Water.dyQ_bounds y hy, Water.d2Q_nonneg x y, Water.d2Q_le x y hx hy,
    Water.isTransparent_iff x y, Water.alphaQ_bounds d2⟩

theorem hud_geometry :
    hudMainX + hudMainW ≤ canvasW ∧ hudMainY + hudMainH ≤ canvasH ∧
    controlsY + controlsH ≤ canvasH ∧ controlsX canvasW + controlsW ≤ canvasW ∧
    (hudMainX ≤ graphX ∧ graphX + graphW ≤ hudMainX + hudMainW ∧
      hudMainY ≤ graphY ∧ graphY + graphH ≤ hudMainY + hudMainH) ∧
    2 * bannerX canvasW 100 + bannerWidth 100 ≤ canvasW ∧
    bannerY canvasH + 30 ≤ canvasH ∧ floorStripY canvasH + wallStripW ≤ canvasH ∧
    wallStripW ≤ canvasW ∧ rightStripX canvasW + wallStripW ≤ canvasW := by
  exact ⟨Water.hudMain_inside.1, Water.hudMain_inside.2, Water.controlsY_inside,
    Water.controlsX_le (W := canvasW) (by decide), Water.graph_inside_panel,
    (Water.bannerX_centered (W := canvasW) (tw := 100) (by decide)).1,
    Water.bannerY_inside (H := canvasH) (by decide),
    Water.strips_inside (W := canvasW) (H := canvasH) (by decide) (by decide)⟩

theorem learning_graph_mapping (gy gh gx gw i : Nat) (hist : Nat → Int)
    (hg : 32 ≤ gh) (hgw : 12 ≤ gw) (hi : i < historyLen) :
    graphYTop (gy : Int) ≤ graphYZero (gy : Int) (gh : Int) ∧
    (∀ v : Int, 0 ≤ v → v ≤ 100 →
      graphYTop (gy : Int) ≤ graphY95 (gy : Int) (gh : Int) ∧
      graphY95 (gy : Int) (gh : Int) ≤ graphYZero (gy : Int) (gh : Int)) ∧
    (gx + 6 ≤ historyX gx gw i ∧ historyX gx gw i ≤ gx + gw - 6) ∧
    (0 ≤ graphV hist i ∧ graphV hist i ≤ 100) ∧
    (graphYTop (gy : Int) ≤ historyY (gy : Int) (gh : Int) (graphV hist i) ∧
      historyY (gy : Int) (gh : Int) (graphV hist i) ≤ graphYZero (gy : Int) (gh : Int)) ∧
    graphLineX0 gx ≤ graphLineX1 gx gw := by
  have hz := Water.graphYTop_le (gy := (gy : Int)) (gh := (gh : Int)) (by omega)
  have hv := Water.graphV_bounds hist i
  exact ⟨hz, fun v h0 h1 => Water.graphY95_bounds (gy := (gy : Int)) (gh := (gh : Int)) (by omega),
    Water.historyX_bounds hgw hi, hv, Water.historyY_bounds (gy := (gy : Int)) (gh := (gh : Int)) (by omega) hv,
    Water.graphLine_ordered hgw⟩

theorem rock_geometry_and_placement (rx rr : Int) (hrr : 0 ≤ rr) (r : Nat) (hr : 18 ≤ r ∧ r ≤ 130) :
    rockBodyX rx rr = rx - rr ∧ rockShadowX rx rr = rx - rr - 3 ∧
    rockCoreX rx rr = rx - rr * 86 / 100 ∧ rockSpecX rx rr = rx - rr * 56 / 100 ∧
    0 ≤ rockBodySize rr ∧ 0 ≤ rockShadowSize rr ∧ 0 ≤ rockCoreSize rr ∧
    0 ≤ rockSpecSize rr ∧
    (18 ≤ shrinkRockRadius r ∧ shrinkRockRadius r ≤ 130) ∧
    (18 ≤ growRockRadius r ∧ growRockRadius r ≤ 130) ∧
    (18 ≤ placeRockRadius0 ∧ placeRockRadius0 ≤ 130) ∧
    middleRemoveRadius < xRemoveRadius := by
  have hs := Water.rock_sizes_nonneg hrr
  exact ⟨rfl, rfl, rfl, rfl, hs.1, hs.2.1, hs.2.2.1, hs.2.2.2,
    Water.shrinkRockRadius_bounds hr.2, Water.growRockRadius_bounds hr.1,
    Water.placeRockRadius0_bounds, Water.xRemoveRadius_gt_middle⟩

theorem smoothing_and_lerp (a b w : Int) (hw : 0 ≤ w ∧ w ≤ 100) :
    (a ≤ b → a ≤ lerpPct a b w ∧ lerpPct a b w ≤ b) ∧
    (b ≤ a → b ≤ lerpPct a b w ∧ lerpPct a b w ≤ a) ∧
    lerpPct a b 0 = a ∧ lerpPct a b 100 = b ∧
    (∀ c : Int, a ≤ c → a ≤ smoothSim a c ∧ smoothSim a c ≤ c) ∧
    (∀ c : Int, a ≤ c → a ≤ smoothRender a c ∧ smoothRender a c ≤ c) ∧
    (∀ c : Int, a ≤ c → a ≤ smoothFps a c ∧ smoothFps a c ≤ c) ∧
    0 ≤ stirDelta 100 ∧ stirDelta 100 ≤ 100 := by
  refine ⟨fun h => Water.lerpPct_bounds hw h, fun h => Water.lerpPct_bounds' hw h,
    Water.lerpPct_zero a b, Water.lerpPct_hundred a b, ?_, ?_, ?_,
    Water.stirDelta_nonneg (by decide), Water.stirDelta_le (by decide)⟩
  · intro c h1
    exact Water.lerpPct_bounds (by decide) h1
  · intro c h1
    exact Water.lerpPct_bounds (by decide) h1
  · intro c h1
    exact Water.lerpPct_bounds (by decide) h1

theorem auto_graduation (enabled graduated : Bool) (mode steps r2Q10 : Nat) (h : mode < 3) :
    (shouldGraduate enabled graduated mode steps r2Q10 = true ↔
      enabled = true ∧ graduated = false ∧ mode = 0 ∧ 120000 ≤ steps ∧ 975 ≤ r2Q10) ∧
    modeAfter enabled graduated mode steps r2Q10 < 3 ∧
    (shouldGraduate enabled graduated mode steps r2Q10 = true →
      modeAfter enabled graduated mode steps r2Q10 = modeNeural) ∧
    (shouldGraduate enabled graduated mode steps r2Q10 = false →
      modeAfter enabled graduated mode steps r2Q10 = mode) ∧
    (shouldGraduate enabled graduated mode steps r2Q10 = true →
      bannerAfter enabled graduated mode steps r2Q10 5 = 300) := by
  refine ⟨Water.shouldGraduate_iff enabled graduated mode steps r2Q10,
    Water.modeAfter_lt h, ?_, ?_, ?_⟩
  · intro hs
    unfold modeAfter
    rw [hs]
    rfl
  · intro hs
    unfold modeAfter
    rw [hs]
    rfl
  · intro hs
    unfold bannerAfter
    rw [hs]
    rfl

theorem gravity_presets (p : Nat) :
    (gravX 0, gravY 0, gravScale 0) = (0, 100, 100) ∧
    (gravX 1, gravY 1, gravScale 1) = (55, 85, 100) ∧
    (gravX 2, gravY 2, gravScale 2) = (-55, 85, 100) ∧
    (gravX 3, gravY 3, gravScale 3) = (0, 0, 0) ∧
    (gravX 4, gravY 4, gravScale 4) = (0, -100, 100) ∧
    gravityPreset0 = 0 ∧ nextGravity 0 = 1 ∧ nextGravity 4 = 0 ∧ nextGravity p < 5 := by
  exact ⟨Water.gravity_down, Water.gravity_right, Water.gravity_left,
    Water.gravity_zero, Water.gravity_up, rfl, by decide, Water.nextGravity_wrap,
    Water.nextGravity_lt p⟩

theorem mode_and_view_cycling (v : Nat) (m : Nat) :
    nextMode 0 = 1 ∧ nextMode 1 = 2 ∧ nextMode 2 = 0 ∧ nextMode m < 3 ∧
    toggleView 0 = 1 ∧ toggleView 1 = 0 ∧ toggleView v < 2 ∧
    toggleView (toggleView 0) = 0 ∧ toggleView (toggleView 1) = 1 := by
  exact ⟨Water.nextMode_train, Water.nextMode_neural, Water.nextMode_ref,
    Water.nextMode_lt m, by decide, by decide, Water.toggleView_lt v,
    Water.toggleView_invol (v := 0) (by decide), Water.toggleView_invol (v := 1) (by decide)⟩

theorem banner_ticks :
    bannerTicks 0 = 90 ∧ bannerTicks 1 = 120 ∧ bannerTicks 2 = 140 ∧
    bannerTicks 3 = 160 ∧ bannerTicks 4 = 180 ∧ bannerTicks 5 = 200 ∧
    bannerTicks 6 = 240 ∧ bannerTicks 7 = 300 ∧ bannerTicks 9 = 0 ∧
    tickDown 5 = 4 ∧ tickDown 0 = 0 ∧ tickDown 5 ≤ 5 ∧ (setBanner 123).2 = 123 := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    Water.tickDown_pos (by decide), by decide, Water.tickDown_le 5, rfl⟩

theorem argb_packing (a lum : Nat) (ha : a < 256) (hl : lum < 256) :
    pixelOf a lum = (a <<< 24) + ((lum <<< 16) + ((lum <<< 8) + 255)) ∧
    pixelOf a lum / 16777216 = a ∧ pixelOf a lum / 65536 % 256 = lum ∧
    pixelOf a lum / 256 % 256 = lum ∧ pixelOf a lum % 256 = 255 ∧
    pixelOf a lum < 4294967296 ∧
    (255 <<< 8 ||| 255) = (255 <<< 8 + 255) ∧
    aOf 512 ≤ 255 ∧ 220 ≤ lumOf 512 ∧ lumOf 512 ≤ 255 := by
  exact ⟨Water.pixelOf_bits ha hl, Water.pixelOf_alpha ha hl, Water.pixelOf_red ha hl,
    Water.pixelOf_green ha hl, Water.pixelOf_blue ha hl, Water.pixelOf_lt ha hl,
    Water.or_add_of_lt (by decide : 255 < 2 ^ 8), Water.aOf_le 512,
    (Water.lumOf_bounds (by decide) (by decide)).1,
    (Water.lumOf_bounds (by decide) (by decide)).2⟩

theorem scene_presets :
    pctOf 58 canvasW = 928 ∧ pctOf 78 canvasH = 702 ∧
    pctOf 78 canvasW = 1248 ∧ pctOf 68 canvasH = 612 ∧
    pctOf 50 canvasW = 800 ∧ pctOf 78 canvasH = 702 ∧
    (18 ≤ damRock1R ∧ damRock1R ≤ 130) ∧
    (18 ≤ damRock2R ∧ damRock2R ≤ 130) ∧
    (18 ≤ twinRockR ∧ twinRockR ≤ 130) ∧
    batchCapacity numMolecules = 102048 ∧
    addRockCount 5 ≤ batchCapacity numMolecules := by
  exact ⟨Water.dam_rock1_x, Water.dam_rock1_y, Water.dam_rock2_x, Water.dam_rock2_y,
    Water.twin_rock_x, Water.twin_rock_y, Water.damRock1R_bounds, Water.damRock2R_bounds,
    Water.twinRockR_bounds, Water.batchCapacity_molecules,
    Water.addRockCount_le (by have h := Water.batchCapacity_molecules; omega)⟩

end WaterChallenge
