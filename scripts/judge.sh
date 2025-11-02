# 定义矩阵文件所在的基础目录，需要修改为真实目录
MATRIX_DIR="./sparseMatrixSet"

for i in $(seq 1 80)
do
    MTX_FILE="${MATRIX_DIR}/mtx${i}.bin"
    
    if [ -f "$MTX_FILE" ]; then
        echo "================================================="
        echo "Running GMRES for mtx${i}.bin"
        echo "================================================="
        ./gmres "$MTX_FILE"
    else
        echo "Warning: Matrix file $MTX_FILE not found, skipping."
    fi
done

echo "All tests finished."
