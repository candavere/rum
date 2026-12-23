import Rum.Exec
import Rum.Oracle
import Rum.CorePlan

def demos : List String :=
  ["true", "false", "(if true true false)", "(if false true false)",
   "(if (if true false true) true false)"]

def batchLine (idx : Nat) (src : String) : String :=
  s!"{idx}|{Rum.Oracle.oracleLine 100000 src}"

def runBatch (path : String) : IO Unit := do
  let content <- IO.FS.readFile path
  let lines := content.splitOn "\n"
  for (line, idx) in lines.zipIdx do
    if !line.trim.isEmpty then
      IO.println (batchLine idx line)

def runReplay (tyName bytesCsv epsStr encStr expectedStr exStr mxStr : String) : IO Unit := do
  let out := Rum.replayLine tyName bytesCsv epsStr encStr expectedStr exStr mxStr
  IO.println out
  if !out.startsWith "ACCEPT|" then
    IO.Process.exit 1

def main (args : List String) : IO Unit :=
  match args with
  | ["--batch", path] => runBatch path
  | ["--replay", tyName, bytesCsv, epsStr, encStr, expectedStr] =>
      runReplay tyName bytesCsv epsStr encStr expectedStr "0/1" "1/1"
  | ["--replay", tyName, bytesCsv, epsStr, encStr, expectedStr, exStr, mxStr] =>
      runReplay tyName bytesCsv epsStr encStr expectedStr exStr mxStr
  | _ =>
      for t in demos do
        IO.println (Rum.Exec.oracle t)
