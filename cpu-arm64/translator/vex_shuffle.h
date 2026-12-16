// Register shuffles used by GT7 startup. Operand indices refer to guest YMM registers.
enum ArmgtShuffle {
    VexInsertF128 = 1,
    VexPermilPs,
    VexShufflePs,
    VexShufflePd,
    VexMovDdup,
    VexMovSldup,
    VexBlendPs,
};
