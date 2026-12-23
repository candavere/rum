import Rum.General

noncomputable section

namespace Rum

lemma linIn_coord {T : Table} {y : Nat} (i : Fin 2)
    {P : VEnv T → Sem Ty.bool} (hP : IsLinearIn T y P) :
    IsLinearIn T y (fun env => P env i) := by
  constructor
  · intro env u v; simpa using congrFun (hP.1 env u v) i
  · intro env c u; simpa using congrFun (hP.2 env c u) i

lemma linIn_smul_const {T : Table} {y : Nat} {t : Ty} {C : VEnv T → ℝ} {L : Sem t}
    (hC : IsLinearIn T y C) : IsLinearIn T y (fun env => C env • L) := by
  constructor
  · intro env u v
    change C (vupd T env y (u + v)) • L = C (vupd T env y u) • L + C (vupd T env y v) • L
    rw [hC.1 env u v, add_smul]
  · intro env c u
    change C (vupd T env y (c • u)) • L = c • (C (vupd T env y u) • L)
    rw [hC.2 env c u, smul_V]

lemma linIn_smul_invariant {T : Table} {y : Nat} {t : Ty}
    {C : VEnv T → ℝ} {L : VEnv T → Sem t}
    (hC : IsLinearIn T y C) (hL : ∀ env w, L (vupd T env y w) = L env) :
    IsLinearIn T y (fun env => C env • L env) := by
  constructor
  · intro env u v
    change C (vupd T env y (u + v)) • L (vupd T env y (u + v)) =
      C (vupd T env y u) • L (vupd T env y u) + C (vupd T env y v) • L (vupd T env y v)
    rw [hC.1 env u v, hL env (u + v), hL env u, hL env v, add_smul]
  · intro env c u
    change C (vupd T env y (c • u)) • L (vupd T env y (c • u)) =
      c • (C (vupd T env y u) • L (vupd T env y u))
    rw [hC.2 env c u, hL env (c • u), hL env u, smul_V]

lemma linIn_const_smul {T : Table} {y : Nat} {t : Ty}
    {C : VEnv T → ℝ} {L : VEnv T → Sem t}
    (hC : ∀ env w, C (vupd T env y w) = C env) (hL : IsLinearIn T y L) :
    IsLinearIn T y (fun env => C env • L env) := by
  constructor
  · intro env u v
    change C (vupd T env y (u + v)) • L (vupd T env y (u + v)) =
      C (vupd T env y u) • L (vupd T env y u) + C (vupd T env y v) • L (vupd T env y v)
    rw [hC env (u + v), hC env u, hC env v, hL.1 env u v, smul_add]
  · intro env c u
    change C (vupd T env y (c • u)) • L (vupd T env y (c • u)) =
      c • (C (vupd T env y u) • L (vupd T env y u))
    rw [hC env (c • u), hC env u, hL.2 env c u]
    rw [smul_comm]

lemma linIn_add {T : Table} {y : Nat} {t : Ty} {A B : VEnv T → Sem t}
    (hA : IsLinearIn T y A) (hB : IsLinearIn T y B) :
    IsLinearIn T y (fun env => A env + B env) := by
  constructor
  · intro env u v
    change A (vupd T env y (u + v)) + B (vupd T env y (u + v)) =
      (A (vupd T env y u) + B (vupd T env y u)) + (A (vupd T env y v) + B (vupd T env y v))
    rw [hA.1 env u v, hB.1 env u v]
    simp [add_assoc, add_comm, add_left_comm]
  · intro env c u
    change A (vupd T env y (c • u)) + B (vupd T env y (c • u)) =
      c • (A (vupd T env y u) + B (vupd T env y u))
    rw [hA.2 env c u, hB.2 env c u, smul_add]

lemma linIn_comp {T : Table} {x : Nat} {t : Ty} (R : Sem t →ₗ[ℝ] Sem t)
    {Z : VEnv T → Sem t} (hZ : IsLinearIn T x Z) :
    IsLinearIn T x (fun env => R (Z env)) := by
  constructor
  · intro env u v
    change R (Z (vupd T env x (u + v))) = R (Z (vupd T env x u)) + R (Z (vupd T env x v))
    rw [hZ.1 env u v, R.map_add]
  · intro env c u
    change R (Z (vupd T env x (c • u))) = c • R (Z (vupd T env x u))
    rw [hZ.2 env c u, R.map_smul]

lemma linIn_csmul {T : Table} {x : Nat} {t : Ty} (c : ℝ) {L : VEnv T → Sem t}
    (hL : IsLinearIn T x L) : IsLinearIn T x (fun env => c • L env) := by
  constructor
  · intro env u v
    change c • L (vupd T env x (u + v)) = c • L (vupd T env x u) + c • L (vupd T env x v)
    rw [hL.1 env u v, smul_add]
  · intro env cc u
    change c • L (vupd T env x (cc • u)) = cc • (c • L (vupd T env x u))
    rw [hL.2 env cc u, smul_comm]

lemma linIn_finset_sum {T : Table} {x : Nat} {t : Ty} (s : Finset Nat) (c : Nat → ℝ)
    (V : Nat → VEnv T → Sem t) (hV : ∀ n ∈ s, IsLinearIn T x (V n)) :
    IsLinearIn T x (fun env => ∑ n ∈ s, c n • V n env) := by
  classical
  induction s using Finset.induction_on with
  | empty => constructor <;> simp [IsLinearIn]
  | insert a s ha ih =>
      simp only [Finset.sum_insert, ha, Bool.false_eq_true, not_false_eq_true]
      apply linIn_add
      · apply linIn_csmul; exact hV a (by simp)
      · apply ih; intro n hn; exact hV n (by simp [hn])

lemma linIn_pow {T : Table} {x : Nat} {t : Ty} (S : Sem t →ₗ[ℝ] Sem t)
    {Z : VEnv T → Sem t} (hZ : IsLinearIn T x Z) :
    ∀ n : Nat, IsLinearIn T x (fun env => (S ^ n) (Z env)) := by
  intro n
  induction n with
  | zero =>
      change IsLinearIn T x (fun env => Z env)
      exact hZ
  | succ n ih =>
      rw [pow_succ']
      change IsLinearIn T x (fun env => S ((S ^ n) (Z env)))
      exact linIn_comp S ih

lemma use_eq_of_same_residual {e₁ e₂ : Term} {δ ρ : Ids}
    (h1 : ρ = rem δ (use e₁)) (h2 : ρ = rem δ (use e₂)) :
    ∀ k ∈ δ, use e₁ k = use e₂ k := by
  intro k hk
  have hrem : rem δ (use e₁) = rem δ (use e₂) := by rw [← h1, ← h2]
  have hk1 : k ∈ rem δ (use e₁) ↔ use e₁ k = false := by
    rw [rem_mem]; simp [hk]
  have hk2 : k ∈ rem δ (use e₂) ↔ use e₂ k = false := by
    rw [rem_mem]; simp [hk]
  cases hu1 : use e₁ k <;> cases hu2 : use e₂ k <;>
    simp [hu1, hu2] at hk1 hk2 hrem ⊢
  · rw [hrem] at hk1; exact hk2 hk1
  · rw [← hrem] at hk2; exact hk1 hk2

/-- The body of a well-typed iteration consumes its bound variable. -/
lemma iter_step_consumed {T : Table} {y : Nat} {t : Ty} {s : Term}
    (ds : Strict T s t [y] []) : y ∈ consumedIds s [y] := by
  have hsres : [] = rem [y] (use s) := (residual_and_support ds).1
  have hyuse : use s y = true := by
    have hynr : y ∉ rem [y] (use s) := by rw [← hsres]; simp
    cases hu : use s y with
    | false =>
        exfalso
        apply hynr
        rw [rem_mem]
        exact ⟨by simp, hu⟩
    | true => rfl
  simpa [consumedIds, take] using
    (List.mem_filter.mpr ⟨by simp, hyuse⟩ : y ∈ [y].filter (use s))

/-- The bundled exact denotation: function, linearity in consumed binders, and
    invariance outside them, by structural recursion on the typing derivation. -/
noncomputable def denote {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids} :
    Strict T e t Γ ρ → Bundle T e t Γ := by
  intro d
  induction d with
  | truth =>
      rename_i Γ
      refine ⟨fun _ => bVec true, ?_, ?_⟩
      · intro x hx
        exfalso
        simp [consumedIds, take, use, empty] at hx
      · intro y hy env w; rfl
  | falsity =>
      rename_i Γ
      refine ⟨fun _ => bVec false, ?_, ?_⟩
      · intro x hx
        exfalso
        simp [consumedIds, take, use, empty] at hx
      · intro y hy env w; rfl
  | zero =>
      rename_i Γ
      refine ⟨fun _ => nVec 0, ?_, ?_⟩
      · intro x hx
        exfalso
        simp [consumedIds, take, use, empty] at hx
      · intro y hy env w; rfl
  | var =>
      rename_i Γ b t hb hT
      refine ⟨fun env => tyOf_eq hT ▸ env b, ?_, ?_⟩
      · intro x hx
        have hxone : (x == b) = true := by
          have hx' : x ∈ Γ.filter (one b) := by simpa [consumedIds, take] using hx
          simpa [one] using (List.mem_filter.mp hx').2
        have hxb : x = b := beq_iff_eq.mp hxone
        subst x
        constructor
        · intro env u v
          simp [vupd_same, semCast_add]
        · intro env c u
          simp [vupd_same, semCast_smul]
      · intro y hy env w
        have hyb : y ≠ b := by
          intro h
          apply hy
          subst y
          simp [consumedIds, take, use, one, hb]
        simp [vupd_noteq T env y b (Ne.symm hyb) w]
  | succ =>
      rename_i n Γ ρ dn ihn
      refine ⟨fun env => genNatSucc (bundleFun ihn env), ?_, ?_⟩
      · intro x hx
        have hx' : x ∈ consumedIds n Γ := by simpa [consumedIds, use] using hx
        have hlin := bundleLin ihn x hx'
        constructor
        · intro env u v
          change genNatSucc (bundleFun ihn (vupd T env x (u + v))) =
            genNatSucc (bundleFun ihn (vupd T env x u))
              + genNatSucc (bundleFun ihn (vupd T env x v))
          rw [hlin.1 env u v, genNatSucc_add]
        · intro env c u
          change genNatSucc (bundleFun ihn (vupd T env x (c • u))) =
            c • genNatSucc (bundleFun ihn (vupd T env x u))
          rw [hlin.2 env c u, genNatSucc_smul]
      · intro y hy env w
        have hy' : y ∉ consumedIds n Γ := by simpa [consumedIds, use] using hy
        change genNatSucc (bundleFun ihn (vupd T env y w)) = genNatSucc (bundleFun ihn env)
        rw [bundleInv ihn y hy' env w]
  | app =>
      rename_i f a t Γ δ x ρ df dx ihf ihx
      have hδeq : δ = rem Γ (use f) := (residual_and_support df).1
      let F : VEnv T → Sem a →ₗ[ℝ] Sem t :=
        fun env => (show Sem a →ₗ[ℝ] Sem t from bundleFun ihf env)
      refine ⟨fun env => F env (bundleFun ihx env), ?_, ?_⟩
      · intro y hy
        have hyapp : y ∈ Γ.filter (plus (use f) (use x)) := by
          simpa [consumedIds, take, use] using hy
        have hyΓ := (List.mem_filter.mp hyapp).1
        have hplus := (List.mem_filter.mp hyapp).2
        cases huf : use f y with
        | false =>
            have hux : use x y = true := by simpa [plus, huf] using hplus
            have hyfnot : y ∉ consumedIds f Γ := by
              intro hyf
              have hu := (List.mem_filter.mp hyf).2
              rw [huf] at hu
              contradiction
            have hyf_inv := bundleInv ihf y hyfnot
            have hyδmem : y ∈ δ := by
              rw [hδeq, rem_mem]
              exact ⟨hyΓ, huf⟩
            have hyxmem : y ∈ consumedIds x δ := by
              simpa [consumedIds, take] using
                (List.mem_filter.mpr ⟨hyδmem, hux⟩ : y ∈ δ.filter (use x))
            have hGlin : IsLinearIn T y (bundleFun ihx) := bundleLin ihx y hyxmem
            have hFinv : ∀ env w, F (vupd T env y w) = F env := by
              intro env w; dsimp [F]; rw [bundleInv ihf y hyfnot env w]
            exact linIn_apply_right hFinv hGlin
        | true =>
            have hyfmem : y ∈ consumedIds f Γ := by
              simpa [consumedIds, take] using
                (List.mem_filter.mpr ⟨hyΓ, huf⟩ : y ∈ Γ.filter (use f))
            have hyδnot : y ∉ δ := by
              rw [hδeq, rem_mem]
              simp [huf]
            have hyxnot : y ∉ consumedIds x δ := by
              intro hyx
              have hyδm := (List.mem_filter.mp (by simpa [consumedIds, take] using hyx)).1
              exact hyδnot hyδm
            have hFlin : IsLinearIn T y F := by
              dsimp [F]; exact bundleLin ihf y hyfmem
            have hGinv : ∀ env w, bundleFun ihx (vupd T env y w) = bundleFun ihx env :=
              bundleInv ihx y hyxnot
            exact linIn_apply_left hFlin hGinv
      · intro y hy env w
        have hyapp : y ∉ Γ.filter (plus (use f) (use x)) := by
          simpa [consumedIds, take, use] using hy
        have hyfnot : y ∉ consumedIds f Γ := by
          intro hyf
          apply hyapp
          have hyΓ := (List.mem_filter.mp hyf).1
          have huf := (List.mem_filter.mp hyf).2
          exact List.mem_filter.mpr ⟨hyΓ, by simp [plus, huf]⟩
        have hyxnot : y ∉ consumedIds x δ := by
          intro hyx
          apply hyapp
          have hx' : y ∈ δ.filter (use x) := by simpa [consumedIds, take] using hyx
          have hyδ := (List.mem_filter.mp hx').1
          have hux := (List.mem_filter.mp hx').2
          have hyrem : y ∈ rem Γ (use f) := by rw [← hδeq]; exact hyδ
          have hyΓ : y ∈ Γ := ((rem_mem Γ (use f) y).1 hyrem).1
          exact List.mem_filter.mpr ⟨hyΓ, by simp [plus, hux]⟩
        dsimp [F]
        rw [bundleInv ihf y hyfnot env w, bundleInv ihx y hyxnot env w]
  | cond =>
      rename_i p Γ δ l t ρ r dp dl dr ihp ihl ihr
      have hδp : δ = rem Γ (use p) := (residual_and_support dp).1
      have hρl : ρ = rem δ (use l) := (residual_and_support dl).1
      have hρr : ρ = rem δ (use r) := (residual_and_support dr).1
      have huse_lr : ∀ k ∈ δ, use l k = use r k := use_eq_of_same_residual hρl hρr
      let P : VEnv T → Fin 2 → ℝ := fun env => (show Fin 2 → ℝ from bundleFun ihp env)
      let L := bundleFun ihl
      let R := bundleFun ihr
      refine ⟨fun env => P env 0 • L env + P env 1 • R env, ?_, ?_⟩
      · intro y hy
        have hyall : y ∈ Γ.filter (plus (use p) (plus (use l) (use r))) := by
          simpa [consumedIds, take, use] using hy
        have hyΓ := (List.mem_filter.mp hyall).1
        have hall := (List.mem_filter.mp hyall).2
        cases hup : use p y with
        | false =>
            have hypnot : y ∉ consumedIds p Γ := by
              intro hyp
              have hu := (List.mem_filter.mp hyp).2
              rw [hup] at hu
              contradiction
            have hrest : plus (use l) (use r) y = true := by simpa [plus, hup] using hall
            have hyδ : y ∈ δ := by rw [hδp, rem_mem]; exact ⟨hyΓ, hup⟩
            have hully : use l y = true := by
              have hor : use l y = true ∨ use r y = true := by simpa [plus] using hrest
              exact hor.elim id (fun hur => by rw [huse_lr y hyδ]; exact hur)
            have hurly : use r y = true := by rw [← huse_lr y hyδ]; exact hully
            have hylmem : y ∈ consumedIds l δ := by
              simpa [consumedIds, take] using
                (List.mem_filter.mpr ⟨hyδ, hully⟩ : y ∈ δ.filter (use l))
            have hyrmem : y ∈ consumedIds r δ := by
              simpa [consumedIds, take] using
                (List.mem_filter.mpr ⟨hyδ, hurly⟩ : y ∈ δ.filter (use r))
            have hLlin : IsLinearIn T y L := by dsimp [L]; exact bundleLin ihl y hylmem
            have hRlin : IsLinearIn T y R := by dsimp [R]; exact bundleLin ihr y hyrmem
            have hP0inv : ∀ env w, P (vupd T env y w) 0 = P env 0 := by
              intro env w; dsimp [P]; exact congrFun (bundleInv ihp y hypnot env w) 0
            have hP1inv : ∀ env w, P (vupd T env y w) 1 = P env 1 := by
              intro env w; dsimp [P]; exact congrFun (bundleInv ihp y hypnot env w) 1
            exact linIn_add (linIn_const_smul hP0inv hLlin) (linIn_const_smul hP1inv hRlin)
        | true =>
            have hypmem : y ∈ consumedIds p Γ := by
              simpa [consumedIds, take] using
                (List.mem_filter.mpr ⟨hyΓ, hup⟩ : y ∈ Γ.filter (use p))
            have hP_lin : IsLinearIn T y P := by dsimp [P]; exact bundleLin ihp y hypmem
            have hP0lin := linIn_coord 0 hP_lin
            have hP1lin := linIn_coord 1 hP_lin
            have hyδnot : y ∉ δ := by rw [hδp, rem_mem]; simp [hup]
            have hylnot : y ∉ consumedIds l δ := by
              intro hyl
              have hyδm := (List.mem_filter.mp (by simpa [consumedIds, take] using hyl)).1
              exact hyδnot hyδm
            have hrnot : y ∉ consumedIds r δ := by
              intro hyr
              have hyδm := (List.mem_filter.mp (by simpa [consumedIds, take] using hyr)).1
              exact hyδnot hyδm
            have hLinv : ∀ env w, L (vupd T env y w) = L env := by
              dsimp [L]; exact bundleInv ihl y hylnot
            have hRinv : ∀ env w, R (vupd T env y w) = R env := by
              dsimp [R]; exact bundleInv ihr y hrnot
            exact linIn_add (linIn_smul_invariant hP0lin hLinv) (linIn_smul_invariant hP1lin hRinv)
      · intro y hy env w
        have hyall : y ∉ Γ.filter (plus (use p) (plus (use l) (use r))) := by
          simpa [consumedIds, take, use] using hy
        have hsubset_p : consumedIds p Γ ⊆ Γ.filter (plus (use p) (plus (use l) (use r))) := by
          intro k hk
          have hk' : k ∈ Γ.filter (use p) := by simpa [consumedIds, take] using hk
          exact List.mem_filter.mpr ⟨(List.mem_filter.mp hk').1, by
            have ht := (List.mem_filter.mp hk').2; simp [plus, ht]⟩
        have hsub_l : consumedIds l δ ⊆ Γ.filter (plus (use p) (plus (use l) (use r))) := by
          intro k hk
          have hk' : k ∈ δ.filter (use l) := by simpa [consumedIds, take] using hk
          have hkδ := (List.mem_filter.mp hk').1
          have hkl := (List.mem_filter.mp hk').2
          have hyrem : k ∈ rem Γ (use p) := by rw [← hδp]; exact hkδ
          have hkΓ : k ∈ Γ := ((rem_mem Γ (use p) k).1 hyrem).1
          exact List.mem_filter.mpr ⟨hkΓ, by simp [plus, hkl]⟩
        have hsub_r : consumedIds r δ ⊆ Γ.filter (plus (use p) (plus (use l) (use r))) := by
          intro k hk
          have hk' : k ∈ δ.filter (use r) := by simpa [consumedIds, take] using hk
          have hkδ := (List.mem_filter.mp hk').1
          have hkr := (List.mem_filter.mp hk').2
          have hyrem : k ∈ rem Γ (use p) := by rw [← hδp]; exact hkδ
          have hkΓ : k ∈ Γ := ((rem_mem Γ (use p) k).1 hyrem).1
          exact List.mem_filter.mpr ⟨hkΓ, by simp [plus, hkr]⟩
        have hypnot : y ∉ consumedIds p Γ := fun h => hyall (hsubset_p h)
        have hylnot : y ∉ consumedIds l δ := fun h => hyall (hsub_l h)
        have hrnot : y ∉ consumedIds r δ := fun h => hyall (hsub_r h)
        have hP' := bundleInv ihp y hypnot env w
        have hL' := bundleInv ihl y hylnot env w
        have hR' := bundleInv ihr y hrnot env w
        dsimp [P, L, R] at hP' hL' hR' ⊢
        rw [hP', hL', hR']
  | lam =>
      rename_i Γ b ρ a body t hbΓ hbρ hTb db ihb
      have hρeq : ρ = rem (b :: Γ) (use body) := (residual_and_support db).1
      have hbtrue : use body b = true := by
        cases hu : use body b with
        | false =>
            exfalso
            have hbnr : b ∉ rem (b :: Γ) (use body) := by rw [← hρeq]; exact hbρ
            apply hbnr
            rw [rem_mem]
            exact ⟨by simp, hu⟩
        | true => rfl
      have hbmem : b ∈ consumedIds body (b :: Γ) := by
        simpa [consumedIds, take] using
          (List.mem_filter.mpr ⟨by simp, hbtrue⟩ : b ∈ (b :: Γ).filter (use body))
      have hblin : IsLinearIn T b (bundleFun ihb) := bundleLin ihb b hbmem
      let mk (env : VEnv T) : Sem a →ₗ[ℝ] Sem t :=
        { toFun := fun w => bundleFun ihb (vupd T env b ((tyOf_eq hTb).symm ▸ w))
          map_add' := by
            intro w1 w2
            rw [semCast_add (tyOf_eq hTb).symm w1 w2]
            exact hblin.1 env ((tyOf_eq hTb).symm ▸ w1) ((tyOf_eq hTb).symm ▸ w2)
          map_smul' := by
            intro c w
            rw [semCast_smul (tyOf_eq hTb).symm c w]
            exact hblin.2 env c ((tyOf_eq hTb).symm ▸ w) }
      refine ⟨fun env => (show Sem a →ₗ[ℝ] Sem t from mk env), ?_, ?_⟩
      · intro x hx
        have hxhide : x ∈ Γ.filter (hide b (use body)) := by
          simpa [consumedIds, take, use] using hx
        have hxpair : use body x = true ∧ x ≠ b := by
          have hh := (List.mem_filter.mp hxhide).2
          simpa [hide] using hh
        have hxuse : use body x = true := hxpair.1
        have hxb : x ≠ b := hxpair.2
        have hxmem : x ∈ consumedIds body (b :: Γ) := by
          have hxΓ := (List.mem_filter.mp hxhide).1
          simpa [consumedIds, take] using
            (List.mem_filter.mpr ⟨by simp [hxΓ], hxuse⟩ : x ∈ (b :: Γ).filter (use body))
        have hxlin : IsLinearIn T x (bundleFun ihb) := bundleLin ihb x hxmem
        constructor
        · intro env u v
          apply LinearMap.ext
          intro z
          change bundleFun ihb (vupd T (vupd T env x (u + v)) b ((tyOf_eq hTb).symm ▸ z)) =
            bundleFun ihb (vupd T (vupd T env x u) b ((tyOf_eq hTb).symm ▸ z)) +
              bundleFun ihb (vupd T (vupd T env x v) b ((tyOf_eq hTb).symm ▸ z))
          rw [vupd_comm T env x b hxb (u + v) ((tyOf_eq hTb).symm ▸ z)]
          rw [vupd_comm T env x b hxb u ((tyOf_eq hTb).symm ▸ z)]
          rw [vupd_comm T env x b hxb v ((tyOf_eq hTb).symm ▸ z)]
          exact hxlin.1 (vupd T env b ((tyOf_eq hTb).symm ▸ z)) u v
        · intro env c u
          apply LinearMap.ext
          intro z
          change bundleFun ihb (vupd T (vupd T env x (c • u)) b ((tyOf_eq hTb).symm ▸ z)) =
            c • bundleFun ihb (vupd T (vupd T env x u) b ((tyOf_eq hTb).symm ▸ z))
          rw [vupd_comm T env x b hxb (c • u) ((tyOf_eq hTb).symm ▸ z)]
          rw [vupd_comm T env x b hxb u ((tyOf_eq hTb).symm ▸ z)]
          exact hxlin.2 (vupd T env b ((tyOf_eq hTb).symm ▸ z)) c u
      · intro y hy env w
        apply LinearMap.ext
        intro z
        change bundleFun ihb (vupd T (vupd T env y w) b ((tyOf_eq hTb).symm ▸ z)) =
          bundleFun ihb (vupd T env b ((tyOf_eq hTb).symm ▸ z))
        by_cases hyb : y = b
        · subst y
          rw [vupd_upd_same]
        · have hybody : y ∉ consumedIds body (b :: Γ) := by
            intro hymem
            have hylist : y ∈ (b :: Γ).filter (use body) := by
              simpa [consumedIds, take] using hymem
            have hyuse' : use body y = true := (List.mem_filter.mp hylist).2
            have hycons : y = b ∨ y ∈ Γ := by simpa using (List.mem_filter.mp hylist).1
            have hyΓ : y ∈ Γ := hycons.resolve_left hyb
            apply hy
            simpa [consumedIds, take, use, hide, hyuse', hyb]
              using (List.mem_filter.mpr ⟨hyΓ, (by simp [hide, hyuse', hyb])⟩ :
                y ∈ Γ.filter (hide b (use body)))
          rw [vupd_comm T env y b hyb w ((tyOf_eq hTb).symm ▸ z)]
          exact bundleInv ihb y hybody (vupd T env b ((tyOf_eq hTb).symm ▸ z)) w
  | iter =>
      rename_i Γ y t c δ z ρ s hyΓ hTy dc dz ds ihc idz ids
      have hδeq : δ = rem Γ (use c) := (residual_and_support dc).1
      have hρeq : ρ = rem δ (use z) := (residual_and_support dz).1
      have hsres : [] = rem [y] (use s) := (residual_and_support ds).1
      have hsfit : fits [y] (use s) := (residual_and_support ds).2
      have hyuse : use s y = true := by
        have hynr : y ∉ rem [y] (use s) := by rw [← hsres]; simp
        cases hu : use s y with
        | false =>
            exfalso
            apply hynr
            rw [rem_mem]
            exact ⟨by simp, hu⟩
        | true => rfl
      have hsconn : y ∈ consumedIds s [y] := iter_step_consumed ds
      let S : Sem t →ₗ[ℝ] Sem t := iterStepBundle hTy ids hsconn
      let F (env : VEnv T) : Sem t :=
        (linCombo (fun n => (S ^ n) (bundleFun idz env))) (bundleFun ihc env)
      refine ⟨F, ?_, ?_⟩
      · intro x hx
        have hxall : x ∈ Γ.filter (plus (use c) (plus (use z) (hide y (use s)))) := by
          simpa [consumedIds, take, use] using hx
        have hxuse_c : use c x = true ∨ use z x = true := by
          have h := (List.mem_filter.mp hxall).2
          have hsx : use s x = false := by
            by_contra htrue
            have hsx_true : use s x = true := by
              cases hu : use s x with
              | false => exfalso; exact htrue hu
              | true => rfl
            have hxmem_y : x ∈ [y] := hsfit x hsx_true
            have hxeq : x = y := by simpa using hxmem_y
            have hxΓ := (List.mem_filter.mp hxall).1
            exact hyΓ (hxeq ▸ hxΓ)
          simpa [plus, hide, hsx] using h
        rcases hxuse_c with huc | huz
        · have hxmem : x ∈ consumedIds c Γ := by
            have hxΓ := (List.mem_filter.mp hxall).1
            simpa [consumedIds, take] using
              (List.mem_filter.mpr ⟨hxΓ, huc⟩ : x ∈ Γ.filter (use c))
          have hcf : IsLinearIn T x (bundleFun ihc) := bundleLin ihc x hxmem
          have hxδnot : x ∉ δ := by rw [hδeq, rem_mem]; simp [huc]
          have hznot : x ∉ consumedIds z δ := by
            intro hxz
            have hxδ := (List.mem_filter.mp (by simpa [consumedIds, take] using hxz)).1
            exact hxδnot hxδ
          have hzinv := bundleInv idz x hznot
          constructor
          · intro env u v
            simp only [F]
            rw [hzinv env (u + v), hzinv env u, hzinv env v]
            let V0 : Nat → Sem t := fun n => (S ^ n) (bundleFun idz env)
            change (linCombo V0) (bundleFun ihc (vupd T env x (u + v))) =
              (linCombo V0) (bundleFun ihc (vupd T env x u)) +
                (linCombo V0) (bundleFun ihc (vupd T env x v))
            rw [hcf.1 env u v]
            exact (linCombo V0).map_add _ _
          · intro env a u
            simp only [F]
            rw [hzinv env (a • u), hzinv env u]
            let V0 : Nat → Sem t := fun n => (S ^ n) (bundleFun idz env)
            change (linCombo V0) (bundleFun ihc (vupd T env x (a • u))) =
              a • (linCombo V0) (bundleFun ihc (vupd T env x u))
            rw [hcf.2 env a u]
            exact (linCombo V0).map_smul _ _
        · have hfitz : fits δ (use z) := (residual_and_support dz).2
          have hxδ : x ∈ δ := hfitz x huz
          have hxrem : x ∈ rem Γ (use c) := by simpa [hδeq] using hxδ
          have hxmem : x ∈ consumedIds z δ := by
            simpa [consumedIds, take] using
              (List.mem_filter.mpr ⟨hxδ, huz⟩ : x ∈ δ.filter (use z))
          have hzlin : IsLinearIn T x (bundleFun idz) := bundleLin idz x hxmem
          have hcnot : x ∉ consumedIds c Γ := by
            intro hxc
            have huc' := (List.mem_filter.mp hxc).2
            have hxrem_false : use c x = false := ((rem_mem Γ (use c) x).1 hxrem).2
            rw [huc'] at hxrem_false
            simp at hxrem_false
          have hcinv := bundleInv ihc x hcnot
          constructor
          · intro env u v
            simp only [F]
            rw [hcinv env (u + v), hcinv env u, hcinv env v]
            simp only [linCombo, Finsupp.sum]
            let cfun : Nat → ℝ := fun n => (show Finsupp Nat ℝ from bundleFun ihc env) n
            exact (linIn_finset_sum (bundleFun ihc env).support cfun
              (fun n env => (S ^ n) (bundleFun idz env))
              (fun n _ => linIn_pow S hzlin n)).1 env u v
          · intro env a u
            simp only [F]
            rw [hcinv env (a • u), hcinv env u]
            simp only [linCombo, Finsupp.sum]
            let cfun : Nat → ℝ := fun n => (show Finsupp Nat ℝ from bundleFun ihc env) n
            exact (linIn_finset_sum (bundleFun ihc env).support cfun
              (fun n env => (S ^ n) (bundleFun idz env))
              (fun n _ => linIn_pow S hzlin n)).2 env a u
      · intro x hxinv env w
        have hxall : x ∉ Γ.filter (plus (use c) (plus (use z) (hide y (use s)))) := by
          simpa [consumedIds, take, use] using hxinv
        have hcnot : x ∉ consumedIds c Γ := by
          intro hxc
          apply hxall
          have hxΓ := (List.mem_filter.mp hxc).1
          have huc := (List.mem_filter.mp hxc).2
          exact List.mem_filter.mpr ⟨hxΓ, by simp [plus, huc]⟩
        have hznot : x ∉ consumedIds z δ := by
          intro hxz
          apply hxall
          have hx' : x ∈ δ.filter (use z) := by simpa [consumedIds, take] using hxz
          have hxδ := (List.mem_filter.mp hx').1
          have huz := (List.mem_filter.mp hx').2
          have hxrem : x ∈ rem Γ (use c) := by simpa [hδeq] using hxδ
          have hxΓ := ((rem_mem Γ (use c) x).1 hxrem).1
          exact List.mem_filter.mpr ⟨hxΓ, by simp [plus, huz]⟩
        change (linCombo (fun n => (S ^ n) (bundleFun idz (vupd T env x w))))
            (bundleFun ihc (vupd T env x w)) =
          (linCombo (fun n => (S ^ n) (bundleFun idz env))) (bundleFun ihc env)
        rw [bundleInv ihc x hcnot env w, bundleInv idz x hznot env w]


def iterStepMap {T : Table} {y : Nat} {t : Ty} (hTy : T y = some t) {s : Term}
    (ds : Strict T s t [y] []) : Sem t →ₗ[ℝ] Sem t :=
  iterStepBundle hTy (denote ds) (iter_step_consumed ds)

/-- The compiler, defined by its own structural recursion on the typing
    derivation and carrying a proof that its output equals the source
    denotation. The conditional lower branch is summed before the then branch,
    so the bridge to `denote` is not a definitional equality. -/
noncomputable def compileCert {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) : Σ (f : VEnv T → Sem t), PLift (f = bundleFun (denote d)) := by
  induction d with
  | truth => exact ⟨fun _ => bVec true, PLift.up rfl⟩
  | falsity => exact ⟨fun _ => bVec false, PLift.up rfl⟩
  | zero => exact ⟨fun _ => nVec 0, PLift.up rfl⟩
  | var =>
      rename_i Γ b t hb hT
      exact ⟨fun env => tyOf_eq hT ▸ env b, PLift.up rfl⟩
  | succ =>
      rename_i n Γ ρ dn ihn
      refine ⟨fun env => genNatSucc (ihn.1 env), ?_⟩
      apply PLift.up
      funext env
      change genNatSucc (ihn.1 env) = genNatSucc (bundleFun (denote dn) env)
      rw [ihn.2.down]
  | app =>
      rename_i f a t Γ δ x ρ df dx ihf ihx
      refine ⟨fun env => (show Sem a →ₗ[ℝ] Sem t from ihf.1 env) (ihx.1 env), ?_⟩
      apply PLift.up
      funext env
      change (show Sem a →ₗ[ℝ] Sem t from ihf.1 env) (ihx.1 env) =
        (show Sem a →ₗ[ℝ] Sem t from bundleFun (denote df) env) (bundleFun (denote dx) env)
      rw [ihf.2.down, ihx.2.down]
  | cond =>
      rename_i p Γ δ l t ρ r dp dl dr ihp ihl ihr
      refine ⟨fun env =>
        (show Fin 2 → ℝ from ihp.1 env) 1 • ihr.1 env +
          (show Fin 2 → ℝ from ihp.1 env) 0 • ihl.1 env, ?_⟩
      apply PLift.up
      funext env
      change (show Fin 2 → ℝ from ihp.1 env) 1 • ihr.1 env +
          (show Fin 2 → ℝ from ihp.1 env) 0 • ihl.1 env =
        (show Fin 2 → ℝ from bundleFun (denote dp) env) 0 • bundleFun (denote dl) env +
          (show Fin 2 → ℝ from bundleFun (denote dp) env) 1 • bundleFun (denote dr) env
      rw [ihp.2.down, ihl.2.down, ihr.2.down]
      exact add_comm _ _
  | lam =>
      rename_i Γ b ρ a body t hbΓ hbρ hTb db ihb
      have hρeq : ρ = rem (b :: Γ) (use body) := (residual_and_support db).1
      have hbtrue : use body b = true := by
        cases hu : use body b with
        | false =>
            exfalso
            have hbnr : b ∉ rem (b :: Γ) (use body) := by rw [← hρeq]; exact hbρ
            apply hbnr
            rw [rem_mem]
            exact ⟨by simp, hu⟩
        | true => rfl
      have hbmem : b ∈ consumedIds body (b :: Γ) := by
        simpa [consumedIds, take] using
          (List.mem_filter.mpr ⟨by simp, hbtrue⟩ : b ∈ (b :: Γ).filter (use body))
      have hblin : IsLinearIn T b ihb.1 := by
        rw [ihb.2.down]
        exact bundleLin (denote db) b hbmem
      let mk (env : VEnv T) : Sem a →ₗ[ℝ] Sem t :=
        { toFun := fun w => ihb.1 (vupd T env b ((tyOf_eq hTb).symm ▸ w))
          map_add' := by
            intro w1 w2
            rw [semCast_add (tyOf_eq hTb).symm w1 w2]
            exact hblin.1 env ((tyOf_eq hTb).symm ▸ w1) ((tyOf_eq hTb).symm ▸ w2)
          map_smul' := by
            intro c w
            rw [semCast_smul (tyOf_eq hTb).symm c w]
            exact hblin.2 env c ((tyOf_eq hTb).symm ▸ w) }
      refine ⟨fun env => (show Sem a →ₗ[ℝ] Sem t from mk env), ?_⟩
      apply PLift.up
      funext env
      apply LinearMap.ext
      intro z
      change ihb.1 (vupd T env b ((tyOf_eq hTb).symm ▸ z)) =
        bundleFun (denote db) (vupd T env b ((tyOf_eq hTb).symm ▸ z))
      exact congrFun ihb.2.down (vupd T env b ((tyOf_eq hTb).symm ▸ z))
  | iter =>
      rename_i Γ y t c δ z ρ s hyΓ hTy dc dz ds ihc idz ids
      have hsconn : y ∈ consumedIds s [y] := iter_step_consumed ds
      have hslin : IsLinearIn T y ids.1 := by
        rw [ids.2.down]
        exact bundleLin (denote ds) y hsconn
      let S : Sem t →ₗ[ℝ] Sem t :=
        { toFun := fun w => ids.1 (vupd T (fun _ => 0) y ((tyOf_eq hTy).symm ▸ w))
          map_add' := by
            intro w1 w2
            rw [semCast_add (tyOf_eq hTy).symm w1 w2]
            exact hslin.1 (fun _ => 0) ((tyOf_eq hTy).symm ▸ w1) ((tyOf_eq hTy).symm ▸ w2)
          map_smul' := by
            intro c w
            rw [semCast_smul (tyOf_eq hTy).symm c w]
            exact hslin.2 (fun _ => 0) c ((tyOf_eq hTy).symm ▸ w) }
      refine ⟨fun env =>
        (linCombo (fun n => (S ^ n) (idz.1 env))) (ihc.1 env), ?_⟩
      apply PLift.up
      funext env
      change (linCombo (fun n => (S ^ n) (idz.1 env))) (ihc.1 env) =
        (linCombo (fun n => (iterStepMap hTy ds ^ n) (bundleFun (denote dz) env)))
          (bundleFun (denote dc) env)
      rw [ihc.2.down, idz.2.down]
      apply congrArg (fun V => linCombo V (bundleFun (denote dc) env))
      funext n
      induction n with
      | zero => rfl
      | succ n ihn =>
          rw [pow_succ', pow_succ']
          change S ((S ^ n) (bundleFun (denote dz) env)) =
            iterStepMap hTy ds ((iterStepMap hTy ds ^ n) (bundleFun (denote dz) env))
          rw [ihn]
          change ids.1 (vupd T (fun _ => 0) y
              ((tyOf_eq hTy).symm ▸ (iterStepMap hTy ds ^ n) (bundleFun (denote dz) env))) =
            bundleFun (denote ds) (vupd T (fun _ => 0) y
              ((tyOf_eq hTy).symm ▸ (iterStepMap hTy ds ^ n) (bundleFun (denote dz) env)))
          exact congrFun ids.2.down (vupd T (fun _ => 0) y
            ((tyOf_eq hTy).symm ▸ (iterStepMap hTy ds ^ n) (bundleFun (denote dz) env)))

def compile {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) : VEnv T → Sem t := (compileCert d).1

theorem compile_eq_denote_pointwise {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) (env : VEnv T) :
    compile d env = bundleFun (denote d) env :=
  congrFun (compileCert d).2.down env

theorem compile_cond_eq {T : Table} {p l r : Term} {t : Ty} {Γ δ ρ : Ids}
    (dp : Strict T p Ty.bool Γ δ) (dl : Strict T l t δ ρ) (dr : Strict T r t δ ρ)
    (env : VEnv T) :
    compile (Strict.cond dp dl dr) env =
      (show Fin 2 → ℝ from compile dp env) 0 • compile dl env +
        (show Fin 2 → ℝ from compile dp env) 1 • compile dr env := by
  rw [compile_eq_denote_pointwise (dp.cond dl dr) env]
  change (show Fin 2 → ℝ from bundleFun (denote dp) env) 0 • bundleFun (denote dl) env +
      (show Fin 2 → ℝ from bundleFun (denote dp) env) 1 • bundleFun (denote dr) env = _
  rw [← compile_eq_denote_pointwise dp env,
      ← compile_eq_denote_pointwise dl env,
      ← compile_eq_denote_pointwise dr env]

theorem compile_step_eq {T : Table} {y : Nat} {t : Ty} {s : Term}
    (hTy : T y = some t) (ds : Strict T s t [y] []) (accVec : Sem t) :
    compile ds (vupd T (fun _ => 0) y ((tyOf_eq hTy).symm ▸ accVec)) =
      iterStepMap hTy ds accVec := by
  rw [compile_eq_denote_pointwise ds]
  rfl

theorem compile_iter_eq {T : Table} {Γ : Ids} {y : Nat} {t : Ty}
    {c z s : Term} {δ ρ : Ids} (hyΓ : y ∉ Γ) (hTy : T y = some t)
    (dc : Strict T c Ty.nat Γ δ) (dz : Strict T z t δ ρ) (ds : Strict T s t [y] [])
    (env : VEnv T) :
    compile (Strict.iter hyΓ hTy dc dz ds) env =
      (linCombo (fun n => ((iterStepMap hTy ds) ^ n) (compile dz env))) (compile dc env) := by
  rw [compile_eq_denote_pointwise (Strict.iter hyΓ hTy dc dz ds) env]
  change (linCombo (fun n => ((iterStepMap hTy ds) ^ n) (bundleFun (denote dz) env)))
      (bundleFun (denote dc) env) = _
  rw [← compile_eq_denote_pointwise dc env, ← compile_eq_denote_pointwise dz env]

theorem compile_multilinear {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) :
    ∀ x ∈ consumedIds e Γ, IsLinearIn T x (compile d) := by
  intro x hx
  rw [show compile d = bundleFun (denote d) from (compileCert d).2.down]
  exact bundleLin (denote d) x hx

#print axioms compile_eq_denote_pointwise
#print axioms compile_multilinear
