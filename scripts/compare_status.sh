# What the comparator's exit status means for the calling script (0 same, 3 different, 4 invalid, 2 could not start).
compared() {
  local mode=$1 rc=$2 what=$3
  case $rc in
    0) echo "comparison $what: complete, the same within the tolerance" ;;
    3)
      if [ "$mode" = repeat ]; then
        echo "REPEATABILITY CHECK FAILED ($what): the two runs in the same environment differ; see the comparison report" >&2
        return 3
      fi
      echo "comparison $what: complete and valid; some values or predictions differ from the reference (listed in the report)."
      echo "  This is a result, not an error: different machines and numerical libraries can change the last digits."
      if [ "${IOTESC_REQUIRE_SAME:-0}" = 1 ]; then
        echo "IOTESC_REQUIRE_SAME=1: differences are treated as a failure here" >&2
        return 3
      fi ;;
    4) echo "COMPARISON INVALID OR INCOMPLETE ($what): required files or records are missing, unreadable or duplicated; see the report" >&2
       return 4 ;;
    2) echo "COMPARISON COULD NOT START ($what): wrong arguments, a missing folder or a protected output folder (message above)" >&2
       return 2 ;;
    *) echo "COMPARISON STOPPED WITH AN ERROR ($what): exit status $rc (see the messages above)" >&2
       return "$rc" ;;
  esac
}
