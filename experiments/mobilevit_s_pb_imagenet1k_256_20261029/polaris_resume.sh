#!/bin/bash

resolve_resume_flag() {
  case "${RESUME:-0}" in
    0)
      RESUME_FLAG=()
      ;;
    1)
      RESUME_FLAG=(--resume)
      ;;
    *)
      echo "RESUME must be unset, 0, or 1; got: ${RESUME}" >&2
      return 2
      ;;
  esac
}
