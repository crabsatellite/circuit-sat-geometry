import Mathlib.Tactic

/- Checked local lemmas for the paper. Signal = Boolean function, not wire index.
   This file does not certify the global scheduling argument. -/
namespace GateMoves

variable {α : Type}

def parityGate (sign a b : Bool) := xor (xor a b) sign

theorem star_step (m n : Fin 16) (essential : m.val ∈ [1,2,4,6,7,8,9,11,13,14])
    (essential' : n.val ∈ [1,2,4,6,7,8,9,11,13,14])
    (h : (m.val ^^^ n.val) ∈ [1,2,4,8]) :
    (m.val ∈ [2,4,6,7,14] ↔ n.val ∈ [2,4,6,7,14]) := by
  revert m n
  set_option maxRecDepth 12000 in decide +kernel

theorem root_pins (s a b c d : Bool)
    (h : parityGate s a b = parityGate s c d) : (a = c ↔ b = d) := by
  revert s a b c d
  decide

theorem four_pairs (A B : α → Bool) (full : ∀ a b, ∃ x, A x = a ∧ B x = b)
    (F G : Bool → Bool → Bool)
    (same : ∀ x, F (A x) (B x) = G (A x) (B x)) : F = G := by
  funext a b
  obtain ⟨x,rfl,rfl⟩ := full a b
  exact same x

/-- H is the actual cut response. A source that can be removed from the cut
    cone is one for which changing it leaves H unchanged at both bit values. -/
theorem cut_source (H : α → Bool → Bool) (d d' f : α → Bool) (x y : α)
    (before : ∀ u, H u (d u) = f u) (after : ∀ u, H u (d' u) = f u)
    (flip : d x ≠ d' x) (sensitive : f x ≠ f y) :
    ¬ (∀ t, H y t = H x t) := by
  intro absent
  have cover : d y = d x ∨ d y = d' x := by
    cases hx : d x <;> cases hx' : d' x <;> cases d y <;> simp_all
  apply sensitive
  rw [← before y, absent]
  rcases cover with h|h
  · rw [h, before]
  · rw [h, after]

theorem cone_count (k h : ℕ) (connected : (k+1)+h ≤ 2*h+1) :
    k+1 ≤ h+1 ∧ k+2 ≤ h+2 := by omega

/-- Along a path with one spare, a sequence of inclusions extends
    the initial signal bound to every finite step. -/
theorem path_set (S : Set α) (initial : Set α) (v : ℕ → Set α)
    (start : v 0 ⊆ initial) (vars : S ⊆ initial)
    (step : ∀ n, v (n+1) ⊆ v n ∪ S) (n : ℕ) : v n ⊆ initial := by
  induction n with
  | zero => exact start
  | succ n ih =>
    intro x hx
    rcases step n hx with h|h
    · exact ih h
    · exact vars h

theorem swap_hold (s u f : Bool) : parityGate s u (parityGate s u f) = f := by
  cases s <;> cases u <;> cases f <;> decide

theorem flip_hold (s a b : Bool) :
    let f := parityGate s a b
    parityGate (!s) (!a) f = b ∧ parityGate (!s) (!a) b = f ∧
    parityGate s false f = parityGate (!s) true f ∧
    parityGate s false (parityGate s false f) = f := by
  cases s <;> cases a <;> cases b <;> decide

theorem rotate_hold (a b c : Bool) :
    let f := parityGate false a (parityGate false b c)
    parityGate false (parityGate false a b) f = c ∧
    parityGate false (parityGate false a b) c = f := by
  cases a <;> cases b <;> cases c <;> decide

theorem and_hold (a b c : Bool) :
    let f := a && (b && c)
    (f && (b && c)) = f ∧ (f && c) = f ∧ ((a && b) && c) = f ∧
    ((a && b) && b) = (a && b) ∧ ((a && b) && a) = (a && b) := by
  cases a <;> cases b <;> cases c <;> decide
end GateMoves

#print axioms GateMoves.star_step
#print axioms GateMoves.root_pins
#print axioms GateMoves.four_pairs
#print axioms GateMoves.cut_source
#print axioms GateMoves.cone_count
#print axioms GateMoves.path_set
#print axioms GateMoves.swap_hold
#print axioms GateMoves.flip_hold
#print axioms GateMoves.rotate_hold
#print axioms GateMoves.and_hold
