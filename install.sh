set -euo pipefail
cd -- "$(dirname -- "$0")/Chamfer3D"
python setup.py build_ext --inplace "$@"
