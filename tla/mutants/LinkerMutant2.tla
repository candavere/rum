---------------------------- MODULE LinkerMutant2 ----------------------------
EXTENDS Integers, FiniteSets, TLC
CONSTANTS Mods, Bufs, Versions
MUTANT == 2

Absent == -1
NoTarget == "none"
Modes == {"frozen", "trainable", "type_only"}
Snap == [mode : Modes, vals : [Bufs -> Versions]]
DefSnap == [mode |-> "frozen", vals |-> [b \in Bufs |-> 0]]
NoMod == "none"
NoInfl == [m |-> NoMod, target |-> NoTarget, done |-> {}, tmp |-> [b \in Bufs |-> 0]]
\* sd[m] is a classified snapshot: NoSd (mode "none"), or the saved mode and whether every saved value was the compiled value
NoSd == [mode |-> "none", zero |-> FALSE]
IsZero(v) == \A b \in Bufs : v[b] = 0

VARIABLES alive, mode, bind, priv, store, refs, sd, infl, act
core == <<alive, mode, bind, priv, store, refs, sd, infl>>
vars == <<alive, mode, bind, priv, store, refs, sd, infl, act>>

View(m, b) == IF bind[m][b] = "shared" THEN store[b] ELSE priv[m][b]
ViewP(m, b) == IF bind'[m][b] = "shared" THEN store'[b] ELSE priv'[m][b]
Holders(b) == {m \in Mods : alive[m] /\ bind[m][b] = "shared"}
Acquiring(b) == {m \in Mods : alive[m] /\ infl.m = m /\ infl.target = "frozen" /\ b \in infl.done}
Accept(m, s) == s.mode = mode[m] /\ (mode[m] = "frozen" => \A b \in Bufs : s.vals[b] = 0)

\* release one reference on every buffer in S; free a buffer only when its count reaches zero
Release(S) == /\ refs' = [b \in Bufs |-> IF b \in S THEN refs[b] - 1 ELSE refs[b]]
              /\ store' = [b \in Bufs |-> IF b \in S /\ (refs[b] - 1 = 0 \/ MUTANT = 2) THEN Absent ELSE store[b]]
Acquire(S) == /\ refs' = [b \in Bufs |-> IF b \in S THEN refs[b] + 1 ELSE refs[b]]
              /\ store' = [b \in Bufs |-> IF b \in S /\ store[b] = Absent THEN 0 ELSE store[b]]
Act(k, m, s) == act' = [kind |-> k, m |-> m, snap |-> s]

Init == /\ alive = [m \in Mods |-> FALSE]
        /\ mode = [m \in Mods |-> "frozen"]
        /\ bind = [m \in Mods |-> [b \in Bufs |-> "private"]]
        /\ priv = [m \in Mods |-> [b \in Bufs |-> 0]]
        /\ store = [b \in Bufs |-> Absent]
        /\ refs = [b \in Bufs |-> 0]
        /\ sd = [m \in Mods |-> NoSd]
        /\ infl = NoInfl
        /\ act = [kind |-> "init", m |-> NoMod, snap |-> DefSnap]

Link(m) == /\ ~alive[m]
           /\ alive' = [alive EXCEPT ![m] = TRUE]
           /\ mode' = [mode EXCEPT ![m] = "frozen"]
           /\ bind' = [bind EXCEPT ![m] = [b \in Bufs |-> "shared"]]
           /\ Acquire(Bufs)
           /\ UNCHANGED <<priv, sd, infl>>
           /\ Act("link", m, DefSnap)

SwitchBegin(m, t) == /\ alive[m] /\ infl.m = NoMod /\ t # mode[m]
                     /\ infl' = [m |-> m, target |-> t, done |-> {}, tmp |-> [b \in Bufs |-> 0]]
                     /\ UNCHANGED <<alive, mode, bind, priv, store, refs, sd>>
                     /\ Act("begin", m, DefSnap)

SwitchCopy(m, b) ==
  LET t == infl.target IN
  /\ alive[m] /\ infl.m = m /\ b \notin infl.done
  /\ IF t = "frozen"
       THEN /\ infl' = [infl EXCEPT !.done = @ \cup {b}]
            /\ Acquire({b})
       ELSE /\ \E v \in (IF t = "trainable" THEN {View(m, b)} ELSE Versions) :
                 infl' = [infl EXCEPT !.done = @ \cup {b}, !.tmp[b] = v]
            /\ UNCHANGED <<store, refs>>
  /\ UNCHANGED <<alive, mode, bind, priv, sd>>
  /\ Act("copy", m, DefSnap)

SwitchCommit(m) ==
  LET t == infl.target IN
  /\ alive[m] /\ infl.m = m /\ infl.done = Bufs
  /\ mode' = [mode EXCEPT ![m] = t]
  /\ infl' = NoInfl
  /\ IF t = "frozen"
       THEN /\ bind' = [bind EXCEPT ![m] = [b \in Bufs |-> "shared"]]
            /\ priv' = [priv EXCEPT ![m] = [b \in Bufs |-> 0]]
            /\ UNCHANGED <<store, refs>>
       ELSE IF mode[m] = "frozen"
         THEN IF MUTANT = 1 /\ t = "trainable"
                THEN UNCHANGED <<bind, priv, store, refs>>          \* no clone: stays bound to the shared buffer
              ELSE IF MUTANT = 5 /\ t = "type_only"
                THEN /\ store' = [b \in Bufs |-> infl.tmp[b]]   \* randomizes the shared buffer in place
                     /\ UNCHANGED <<bind, priv, refs>>
              ELSE /\ bind' = [bind EXCEPT ![m] = [b \in Bufs |-> "private"]]
                   /\ priv' = [priv EXCEPT ![m] = infl.tmp]
                   /\ Release(Bufs)
         ELSE /\ priv' = [priv EXCEPT ![m] = infl.tmp]
              /\ UNCHANGED <<bind, store, refs>>
  /\ UNCHANGED <<alive, sd>>
  /\ Act("commit", m, DefSnap)

Train(m) == /\ alive[m] /\ mode[m] = "trainable" /\ infl.m # m
            /\ \E b \in Bufs, v \in Versions :
                 IF bind[m][b] = "shared"
                   THEN /\ store' = [store EXCEPT ![b] = v] /\ UNCHANGED priv
                   ELSE /\ priv' = [priv EXCEPT ![m][b] = v] /\ UNCHANGED store
            /\ UNCHANGED <<alive, mode, bind, refs, sd, infl>>
            /\ Act("train", m, DefSnap)

Fail(m) == LET t == infl.target IN
  /\ alive[m] /\ infl.m = m
  /\ infl' = NoInfl
  /\ IF MUTANT = 3 /\ t # "frozen" /\ mode[m] = "frozen"
       THEN \* half-rebound: buffers copied so far stay rebound to private copies, mode unchanged
            /\ bind' = [bind EXCEPT ![m] = [b \in Bufs |-> IF b \in infl.done THEN "private" ELSE bind[m][b]]]
            /\ priv' = [priv EXCEPT ![m] = [b \in Bufs |-> IF b \in infl.done THEN infl.tmp[b] ELSE priv[m][b]]]
            /\ Release(infl.done)
       ELSE IF t = "frozen" /\ MUTANT # 6
         THEN /\ Release(infl.done) /\ UNCHANGED <<bind, priv>>
         ELSE UNCHANGED <<bind, priv, store, refs>>
  /\ UNCHANGED <<alive, mode, sd>>
  /\ Act("fail", m, DefSnap)

Save(m) == /\ alive[m] /\ infl.m # m
           /\ sd' = [sd EXCEPT ![m] = [mode |-> mode[m], zero |-> \A b \in Bufs : View(m, b) = 0]]
           /\ UNCHANGED <<alive, mode, bind, priv, store, refs, infl>>
           /\ Act("save", m, DefSnap)

\* s ranges over every possible state_dict: ones this module saved and arbitrary or corrupted ones
Load(m, s) ==
  /\ alive[m] /\ infl.m # m
  /\ LET ok == IF MUTANT = 7 THEN (mode[m] = "frozen" => \A b \in Bufs : s.vals[b] = 0) ELSE Accept(m, s) IN
     IF MUTANT = 4 /\ mode[m] = "frozen"
       THEN \* writes the loaded values through the shared binding, then compares, with no rollback
            /\ store' = [b \in Bufs |-> IF bind[m][b] = "shared" THEN s.vals[b] ELSE store[b]]
            /\ UNCHANGED <<priv>>
     ELSE IF ok /\ mode[m] # "frozen"
       THEN /\ priv' = [priv EXCEPT ![m] = IF MUTANT = 8 THEN [b \in Bufs |-> 0] ELSE s.vals]
            /\ UNCHANGED store
       ELSE UNCHANGED <<priv, store>>
  /\ UNCHANGED <<alive, mode, bind, refs, sd, infl>>
  /\ Act("load", m, s)

Drop(m) == /\ alive[m]
           /\ Release({b \in Bufs : bind[m][b] = "shared" \/ (infl.m = m /\ infl.target = "frozen" /\ b \in infl.done)})
           /\ alive' = [alive EXCEPT ![m] = FALSE]
           /\ mode' = [mode EXCEPT ![m] = "frozen"]
           /\ bind' = [bind EXCEPT ![m] = [b \in Bufs |-> "private"]]
           /\ priv' = [priv EXCEPT ![m] = [b \in Bufs |-> 0]]
           /\ sd' = [sd EXCEPT ![m] = NoSd]
           /\ infl' = IF infl.m = m THEN NoInfl ELSE infl
           /\ Act("drop", m, DefSnap)

Next == \E m \in Mods :
          \/ Link(m) \/ Drop(m) \/ Train(m) \/ Fail(m) \/ Save(m) \/ SwitchCommit(m)
          \/ \E t \in Modes : SwitchBegin(m, t)
          \/ \E b \in Bufs : SwitchCopy(m, b)
          \/ \E s \in Snap : Load(m, s)

Spec == Init /\ [][Next]_vars

\* TLC symmetry set: modules and buffers are interchangeable (no CHOOSE, no named module or buffer in any action or in any MUTANT branch)
Sym == Permutations(Mods) \cup Permutations(Bufs)

NoDangling == \A m \in Mods, b \in Bufs : (alive[m] /\ bind[m][b] = "shared") => store[b] # Absent
SharedUnchanged == \A b \in Bufs : store[b] # Absent => store[b] = 0
RefsExact == \A b \in Bufs : refs[b] = Cardinality(Holders(b)) + Cardinality(Acquiring(b))
FrozenSeesCompiled == \A m \in Mods, b \in Bufs : (alive[m] /\ mode[m] = "frozen") => View(m, b) = 0
OthersUnaffected == [][\A other \in Mods, b \in Bufs :
                        (alive[other] /\ alive'[other] /\ act'.m # other) => ViewP(other, b) = View(other, b)]_vars
LoadRejectedIsNoOp == [][(act'.kind = "load" /\ ~Accept(act'.m, act'.snap)) => UNCHANGED core]_vars
SaveLoadRoundTrip == [][(act'.kind = "load" /\ sd[act'.m].mode # "none" /\ act'.snap.mode = sd[act'.m].mode /\ IsZero(act'.snap.vals) = sd[act'.m].zero
                          /\ act'.snap.mode = mode[act'.m])
                        => \A b \in Bufs : ViewP(act'.m, b) = act'.snap.vals[b]]_vars
=============================================================================
