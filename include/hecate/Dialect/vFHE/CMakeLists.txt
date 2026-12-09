# vFHE dialect: marks CKKS ops that should be traced + proven.
# IR/        -- dialect definition + ops (TableGen-driven).
# Transforms/-- passes that walk CKKS ops and insert vfhe.mark annotations.

add_subdirectory(IR)
add_subdirectory(Transforms)
