import Rum.GeneralDenote
import Rum.Eval
import Rum.BigStep
import Mathlib.Tactic

noncomputable section

namespace Rum

theorem compile_linking_part1 {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) (env : VEnv T) :
    compile d env = (denote d).1 env := compile_eq_denote_pointwise d env

/-- The type-indexed logical relation of the core theorem. At Bool and Nat it is
    equality to the ordinary value's encoding. At function type A -> B it
    requires that for every ordinary argument a and semantic argument u related
    at A, and every ordinary value b to which ordinary application to a returns
    a big-step derivation, the semantic function applied to u is related to b at
    B. No relatedness premise is imposed on b. -/
def Rel : (t : Ty) → Val → Sem t → Prop
  | Ty.bool, Val.vb v, u => u = bVec v
  | Ty.nat, Val.vn n, u => u = nVec n
  | Ty.arr a b, Val.vfun body cenv i, F =>
      ∀ (va : Val) (ua : Sem a), Rel a va ua →
        ∀ vb, BigStep ((i, va) :: cenv) body vb →
          Rel b vb ((show Sem a →ₗ[ℝ] Sem b from F) ua)
  | _, _, _ => False

/-- Componentwise relatedness of ordinary and vector environments on the exact
    ordered, leftover-free consumed context of binder ids. -/
def EvRel (T : Table) (Δ : Ids) (envB : Env) (envV : VEnv T) : Prop :=
  ∀ b ∈ Δ, ∃ v, envGet b envB = some v ∧ Rel (tyOf T b) v (envV b)

theorem Rel_cast_fwd {s t : Ty} (h : s = t) (v : Val) (x : Sem s)
    (hrel : Rel s v x) : Rel t v (h ▸ x) := by
  cases h
  exact hrel

theorem Rel_cast_decl {T : Table} {b : Nat} {a : Ty} (h : T b = some a)
    (v : Val) (x : Sem a) (hrel : Rel a v x) :
    Rel (tyOf T b) v ((tyOf_eq h).symm ▸ x) := by
  have hEq := tyOf_eq h
  cases hEq
  exact hrel

theorem evRel_mono {T : Table} {Δ₁ Δ₂ : Ids} (hsub : Δ₁ ⊆ Δ₂)
    {envB : Env} {envV : VEnv T} (hEv : EvRel T Δ₂ envB envV) :
    EvRel T Δ₁ envB envV := by
  intro b hb
  exact hEv b (hsub hb)

theorem evRel_cons {T : Table} {b : Nat} {a : Ty} (h : T b = some a)
    (va : Val) (ua : Sem a) (hrel : Rel a va ua)
    {Γ : Ids} (hbΓ : b ∉ Γ) {envB : Env} {envV : VEnv T}
    (hEv : EvRel T Γ envB envV) :
    EvRel T (b :: Γ) ((b, va) :: envB) (vupd T envV b ((tyOf_eq h).symm ▸ ua)) := by
  intro i hi
  simp only [List.mem_cons] at hi
  rcases hi with rfl | hiΓ
  · exact ⟨va, by simp [envGet], by rw [vupd_same]; exact Rel_cast_decl h va ua hrel⟩
  · obtain ⟨v, hget, hrv⟩ := hEv i hiΓ
    have hne : i ≠ b := by
      intro hib
      subst i
      exact hbΓ hiΓ
    refine ⟨v, ?_, ?_⟩
    · simpa [envGet, hne] using hget
    · have hval : vupd T envV b ((tyOf_eq h).symm ▸ ua) i = envV i := by
        exact vupd_noteq T envV b i hne ((tyOf_eq h).symm ▸ ua)
      rw [hval]
      exact hrv

theorem linCombo_nVec {M : Type} [AddCommMonoid M] [Module ℝ M]
    (V : Nat → M) (k : Nat) : linCombo V (nVec k) = V k := by
  simp [linCombo, nVec, Finsupp.sum_single_index]

theorem genNatSucc_nVec (k : Nat) : genNatSucc (nVec k) = nVec (k + 1) := by
  simp [genNatSucc, nVec, Finsupp.mapDomain]

theorem consumed_succ_subset {T : Table} {n : Term} {Γ ρ : Ids}
    (_dn : Strict T n Ty.nat Γ ρ) :
    consumedIds n Γ ⊆ consumedIds (Term.succ n) Γ := by
  intro i hi
  simpa [consumedIds, take, use] using hi

theorem consumed_app_left {T : Table} {f x : Term} {a t : Ty} {Γ δ : Ids}
    (_df : Strict T f (Ty.arr a t) Γ δ) :
    consumedIds f Γ ⊆ consumedIds (Term.app f x) Γ := by
  intro i hi
  have hi' : i ∈ Γ.filter (use f) := by simpa [consumedIds, take] using hi
  have hΓ := (List.mem_filter.mp hi').1
  have huf := (List.mem_filter.mp hi').2
  change i ∈ Γ.filter (plus (use f) (use x))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, huf]⟩

theorem consumed_app_right {T : Table} {f x : Term} {a t : Ty} {Γ δ : Ids}
    (df : Strict T f (Ty.arr a t) Γ δ) :
    consumedIds x δ ⊆ consumedIds (Term.app f x) Γ := by
  have hδeq : δ = rem Γ (use f) := (residual_and_support df).1
  intro i hi
  have hi' : i ∈ δ.filter (use x) := by simpa [consumedIds, take] using hi
  have hiδ := (List.mem_filter.mp hi').1
  have hux := (List.mem_filter.mp hi').2
  have hΓ := ((rem_mem Γ (use f) i).1 (by simpa [hδeq] using hiδ)).1
  change i ∈ Γ.filter (plus (use f) (use x))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, hux]⟩

theorem consumed_cond_test {T : Table} {p l r : Term} {Γ δ : Ids}
    (_dp : Strict T p Ty.bool Γ δ) :
    consumedIds p Γ ⊆ consumedIds (Term.cond p l r) Γ := by
  intro i hi
  have hi' : i ∈ Γ.filter (use p) := by simpa [consumedIds, take] using hi
  have hΓ := (List.mem_filter.mp hi').1
  have hup := (List.mem_filter.mp hi').2
  change i ∈ Γ.filter (plus (use p) (plus (use l) (use r)))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, hup]⟩

theorem consumed_cond_left {T : Table} {p l r : Term} {Γ δ : Ids}
    (dp : Strict T p Ty.bool Γ δ) :
    consumedIds l δ ⊆ consumedIds (Term.cond p l r) Γ := by
  have hδeq : δ = rem Γ (use p) := (residual_and_support dp).1
  intro i hi
  have hi' : i ∈ δ.filter (use l) := by simpa [consumedIds, take] using hi
  have hiδ := (List.mem_filter.mp hi').1
  have hul := (List.mem_filter.mp hi').2
  have hΓ := ((rem_mem Γ (use p) i).1 (by simpa [hδeq] using hiδ)).1
  change i ∈ Γ.filter (plus (use p) (plus (use l) (use r)))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, hul]⟩

theorem consumed_cond_right {T : Table} {p l r : Term} {Γ δ : Ids}
    (dp : Strict T p Ty.bool Γ δ) :
    consumedIds r δ ⊆ consumedIds (Term.cond p l r) Γ := by
  have hδeq : δ = rem Γ (use p) := (residual_and_support dp).1
  intro i hi
  have hi' : i ∈ δ.filter (use r) := by simpa [consumedIds, take] using hi
  have hiδ := (List.mem_filter.mp hi').1
  have hur := (List.mem_filter.mp hi').2
  have hΓ := ((rem_mem Γ (use p) i).1 (by simpa [hδeq] using hiδ)).1
  change i ∈ Γ.filter (plus (use p) (plus (use l) (use r)))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, hur]⟩

theorem consumed_iter_count {T : Table} {c z s : Term} {y : Nat}
    {Γ δ : Ids} (_dc : Strict T c Ty.nat Γ δ) :
    consumedIds c Γ ⊆ consumedIds (Term.iter c z y s) Γ := by
  intro i hi
  have hi' : i ∈ Γ.filter (use c) := by simpa [consumedIds, take] using hi
  have hΓ := (List.mem_filter.mp hi').1
  have huc := (List.mem_filter.mp hi').2
  change i ∈ Γ.filter (plus (use c) (plus (use z) (hide y (use s))))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, huc]⟩

theorem consumed_iter_base {T : Table} {c z s : Term} {y : Nat}
    {Γ δ : Ids} (dc : Strict T c Ty.nat Γ δ) :
    consumedIds z δ ⊆ consumedIds (Term.iter c z y s) Γ := by
  have hδeq : δ = rem Γ (use c) := (residual_and_support dc).1
  intro i hi
  have hi' : i ∈ δ.filter (use z) := by simpa [consumedIds, take] using hi
  have hiδ := (List.mem_filter.mp hi').1
  have huz := (List.mem_filter.mp hi').2
  have hΓ := ((rem_mem Γ (use c) i).1 (by simpa [hδeq] using hiδ)).1
  change i ∈ Γ.filter (plus (use c) (plus (use z) (hide y (use s))))
  exact List.mem_filter.mpr ⟨hΓ, by simp [plus, huz]⟩

theorem consumedIds_lam {T : Table} {b : Nat} {body : Term} {t : Ty} {Γ ρ : Ids}
    (hbρ : b ∉ ρ) (hbΓ : b ∉ Γ) (db : Strict T body t (b :: Γ) ρ) :
    consumedIds body (b :: Γ) = b :: consumedIds (Term.lam b body) Γ := by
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
  unfold consumedIds take
  simp only [use, List.filter_cons, hbtrue, ↓reduceIte]
  congr 1
  apply filter_congr_in
  intro i hiΓ
  have hne : i ≠ b := by intro h; exact hbΓ (h ▸ hiΓ)
  simp [hide, hne]

/-- Part 2 of the core linking theorem: on any ordinary environment and vector
    environment related on the exact consumed BinderId projection, if ordinary
    big-step evaluation returns a value, the compiler output at the related
    vector environment is related to that value at the result type. -/
theorem compile_linking_part2 {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) :
    ∀ (envB : Env) (envV : VEnv T), EvRel T (consumedIds e Γ) envB envV →
      ∀ v, BigStep envB e v → Rel t v (compile d envV) := by
  induction d with
  | truth =>
      intro envB envV hEv v hv
      cases hv
      rfl
  | falsity =>
      intro envB envV hEv v hv
      cases hv
      rfl
  | zero =>
      intro envB envV hEv v hv
      cases hv
      rfl
  | var =>
      rename_i Γ b t hb hT
      intro envB envV hEv v hv
      cases hv with
      | var hget =>
          have hbmem : b ∈ consumedIds (Term.var b) Γ := by
            simpa [consumedIds, take] using
              (List.mem_filter.mpr ⟨hb, by simp [one]⟩ : b ∈ Γ.filter (one b))
          obtain ⟨w, hget', hrel⟩ := hEv b hbmem
          rw [hget] at hget'
          injection hget' with hvw
          subst v
          exact Rel_cast_fwd (tyOf_eq hT) w (envV b) hrel
  | succ =>
      rename_i n Γ ρ dn ihn
      intro envB envV hEv v hv
      cases hv with
      | succ hn =>
          have hrel := ihn envB envV (evRel_mono (consumed_succ_subset dn) hEv) _ hn
          dsimp [Rel] at hrel
          change Rel Ty.nat (Val.vn (_ + 1)) (genNatSucc (compile dn envV))
          rw [hrel, genNatSucc_nVec]
          rfl
  | cond =>
      rename_i p Γ δ l t ρ r dp dl dr ihp ihl ihr
      intro envB envV hEv v hv
      cases hv with
      | cond_true hp hl =>
          have hrelp := ihp envB envV (evRel_mono (consumed_cond_test dp) hEv)
            (Val.vb true) hp
          dsimp [Rel] at hrelp
          have hrell := ihl envB envV (evRel_mono (consumed_cond_left (T := T) (p := p) (l := l) (r := r) dp) hEv) v hl
          rw [compile_cond_eq dp dl dr envV]
          rw [hrelp]
          simp [bVec]
          exact hrell
      | cond_false hp hr =>
          have hrelp := ihp envB envV (evRel_mono (consumed_cond_test dp) hEv)
            (Val.vb false) hp
          dsimp [Rel] at hrelp
          have hrrel := ihr envB envV (evRel_mono (consumed_cond_right (T := T) (p := p) (l := l) (r := r) dp) hEv) v hr
          rw [compile_cond_eq dp dl dr envV]
          rw [hrelp]
          simp [bVec]
          exact hrrel
  | app =>
      rename_i f a t Γ δ x ρ df dx ihf ihx
      intro envB envV hEv v hv
      cases hv with
      | app hf ha hb =>
          have hrelf := ihf envB envV (evRel_mono (consumed_app_left df) hEv)
            (Val.vfun _ _ _) hf
          have hrelx := ihx envB envV (evRel_mono (consumed_app_right df) hEv) _ ha
          dsimp [Rel] at hrelf
          exact hrelf _ (compile dx envV) hrelx v hb
  | lam =>
      rename_i Γ b ρ a body t hbΓ hbρ hTb db ihb
      intro envB envV hEv v hv
      cases hv with
      | lam =>
          have hcons := consumedIds_lam hbρ hbΓ db
          dsimp [Rel]
          intro va ua hrel vb hbig
          have hEvExt : EvRel T (consumedIds body (b :: Γ)) ((b, va) :: envB)
              (vupd T envV b ((tyOf_eq hTb).symm ▸ ua)) := by
            rw [hcons]
            apply evRel_cons hTb va ua hrel _ hEv
            intro hbmem
            have hb' : b ∈ Γ.filter (hide b (use body)) := by
              simpa [consumedIds, take, use] using hbmem
            exact hbΓ (List.mem_filter.mp hb').1
          have hres := ihb ((b, va) :: envB)
            (vupd T envV b ((tyOf_eq hTb).symm ▸ ua)) hEvExt vb hbig
          change Rel t vb (compile db (vupd T envV b ((tyOf_eq hTb).symm ▸ ua)))
          exact hres
  | iter =>
      rename_i Γ y t c δ z ρ s hyΓ hTy dc dz ds ihc idz ids
      intro envB envV hEv v hv
      cases hv with
      | iter hc hz hi =>
          rename_i k acc
          have hrelc := ihc envB envV (evRel_mono (consumed_iter_count dc) hEv) _ hc
          dsimp [Rel] at hrelc
          have hrelacc := idz envB envV (evRel_mono (consumed_iter_base dc) hEv) acc hz
          let S : Sem t →ₗ[ℝ] Sem t := iterStepMap hTy ds
          have hstep : ∀ (accV : Val) (accVec : Sem t), Rel t accV accVec →
              ∀ v', BigStep ((y, accV) :: envB) s v' → Rel t v' (S accVec) := by
            intro accV accVec hacc v' hbig
            have hEv1 : EvRel T (consumedIds s [y]) ((y, accV) :: envB)
                (vupd T (fun _ => 0) y ((tyOf_eq hTy).symm ▸ accVec)) := by
              apply evRel_mono (T := T) (Δ₁ := consumedIds s [y]) (Δ₂ := [y])
              · intro i hi
                have hi' : i ∈ [y].filter (use s) := by simpa [consumedIds, take] using hi
                exact (residual_and_support ds).2 i (List.mem_filter.mp hi').2
              · intro i hi
                have hiy : i = y := by simpa using hi
                subst i
                exact ⟨accV, by simp [envGet], by
                  rw [vupd_same]
                  exact Rel_cast_decl hTy accV accVec hacc⟩
            have hres := ids ((y, accV) :: envB)
              (vupd T (fun _ => 0) y ((tyOf_eq hTy).symm ▸ accVec)) hEv1 v' hbig
            rw [compile_step_eq hTy ds accVec] at hres
            exact hres
          have hpow : ∀ (n : Nat) (accV : Val) (accVec : Sem t) (res : Val),
              Rel t accV accVec → IterBigStep envB y s n accV res →
              Rel t res ((S ^ n) accVec) := by
            intro n
            induction n with
            | zero =>
                intro accV accVec res hacc hiter
                cases hiter
                exact hacc
            | succ n ihn =>
                intro accV accVec res hacc hiter
                cases hiter with
                | succ hs hi' =>
                    rw [pow_succ]
                    change Rel t res ((S ^ n) (S accVec))
                    exact ihn _ (S accVec) res (hstep accV accVec hacc _ hs) hi'
          rw [compile_iter_eq hyΓ hTy dc dz ds envV]
          rw [hrelc, linCombo_nVec]
          exact hpow k acc (compile dz envV) v hrelacc hi

def encodeBase : (t : Ty) → Val → Sem t
  | Ty.bool, Val.vb b => bVec b
  | Ty.nat, Val.vn n => nVec n
  | _, _ => 0

theorem bVec_ne_zero (b : Bool) : bVec b ≠ (0 : Fin 2 → ℝ) := by
  intro h
  have h1 := congrArg (fun f : Fin 2 → ℝ => f (if b then (0 : Fin 2) else 1)) h
  cases b <;> simp [bVec] at h1

theorem bVec_inj' {b b' : Bool} (h : bVec b = bVec b') : b = b' := by
  cases b <;> cases b'
  · rfl
  · have h1 := congrFun h (0 : Fin 2); simp [bVec] at h1
  · have h1 := congrFun h (0 : Fin 2); simp [bVec] at h1
  · rfl

theorem nVec_ne_zero (n : Nat) : nVec n ≠ (0 : Finsupp Nat ℝ) := by
  intro h
  have h1 := congrArg (fun f : Finsupp Nat ℝ => f n) h
  simp [nVec] at h1

theorem nVec_inj {n m : Nat} (h : nVec n = nVec m) : n = m := by
  by_contra hne
  have h1 := congrArg (fun f : Finsupp Nat ℝ => f n) h
  simp [nVec, Ne.symm hne] at h1

theorem compile_correct_base_a {T : Table} {e : Term} {t : Ty} {ρ : Ids}
    (d : Strict T e t [] ρ) (ht : t = Ty.bool ∨ t = Ty.nat)
    (env : VEnv T) (v : Val) (hv : BigStep [] e v) :
    compile d env = encodeBase t v := by
  have hrel := compile_linking_part2 d [] env
    (by intro b hb; simp [consumedIds, take] at hb) v hv
  rcases ht with rfl | rfl
  · cases v with
    | vb b => exact hrel
    | vn _ => simp [Rel] at hrel
    | vfun _ _ _ => simp [Rel] at hrel
  · cases v with
    | vn n => exact hrel
    | vb _ => simp [Rel] at hrel
    | vfun _ _ _ => simp [Rel] at hrel

theorem compile_correct_base_b {T : Table} {e : Term} {t : Ty} {ρ : Ids}
    (d : Strict T e t [] ρ) (ht : t = Ty.bool ∨ t = Ty.nat)
    (env : VEnv T) (v w : Val) (hv : BigStep [] e v) (hw : w ≠ v) :
    compile d env ≠ encodeBase t w := by
  intro h
  have ha := compile_correct_base_a d ht env v hv
  have hrel := compile_linking_part2 d [] env
    (by intro b hb; simp [consumedIds, take] at hb) v hv
  rw [ha] at h
  rcases ht with rfl | rfl
  · cases v with
    | vb b =>
        cases w with
        | vb b' =>
            dsimp [encodeBase] at h
            have hb : b' = b := bVec_inj' h.symm
            exact hw (by subst b'; rfl)
        | vn _ =>
            dsimp [encodeBase] at h
            exact bVec_ne_zero b h
        | vfun _ _ _ =>
            dsimp [encodeBase] at h
            exact bVec_ne_zero b h
    | vn _ => exact False.elim (by simp [Rel] at hrel)
    | vfun _ _ _ => exact False.elim (by simp [Rel] at hrel)
  · cases v with
    | vn n =>
        cases w with
        | vn m =>
            dsimp [encodeBase] at h
            have hm : m = n := nVec_inj h.symm
            exact hw (by subst m; rfl)
        | vb _ =>
            dsimp [encodeBase] at h
            exact nVec_ne_zero n h
        | vfun _ _ _ =>
            dsimp [encodeBase] at h
            exact nVec_ne_zero n h
    | vb _ => exact False.elim (by simp [Rel] at hrel)
    | vfun _ _ _ => exact False.elim (by simp [Rel] at hrel)

theorem compile_linking {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) :
    (∀ env : VEnv T, compile d env = (denote d).1 env) ∧
    (∀ (envB : Env) (envV : VEnv T), EvRel T (consumedIds e Γ) envB envV →
      ∀ v, BigStep envB e v → Rel t v (compile d envV)) :=
  ⟨compile_linking_part1 d, compile_linking_part2 d⟩

#print axioms evalFuel_sound
#print axioms compile_linking_part1
#print axioms compile_linking_part2
#print axioms compile_linking

end Rum
