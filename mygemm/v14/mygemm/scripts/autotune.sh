#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PROJECT_DIR="$(cd ../.. && pwd)"
TOOLKIT=(python3 "$SCRIPT_DIR/toolkit.py")
NVCC_COMPILER="${NVCC:-nvcc}"
BUILD_DIR="$PROJECT_DIR/build_h100_autotune"
CPU_COUNT="$(getconf _NPROCESSORS_ONLN 2>/dev/null || printf '8')"
JOBS="${AUTOTUNE_JOBS:-$CPU_COUNT}"
if (( JOBS > 16 )); then JOBS=16; fi
KEEP_AUTOTUNE_TMP="${KEEP_AUTOTUNE_TMP:-0}"
export PYTHONDONTWRITEBYTECODE=1

shapes=(
    "4096 4096" "6144 4096" "24576 4096" "4096 12288"
    "5120 5120" "5120 4096" "25600 5120" "5120 12800"
    "2560 5120" "5120 2048" "12800 5120" "5120 6400"
)
if (( $# )); then
    if [[ $# -eq 2 && $1 =~ ^[1-9][0-9]*$ && $2 =~ ^[1-9][0-9]*$ ]]; then
        shapes=("$1 $2")
    else
        shapes=("$@")
    fi
fi

for shape in "${shapes[@]}"; do
    read -r n k extra <<< "$shape"
    if [[ -z ${n:-} || -z ${k:-} || -n ${extra:-} || ! $n =~ ^[1-9][0-9]*$ || ! $k =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid shape '$shape'. Pass each shape as 'N K', for example: bash autotune.sh '4096 4096'" >&2
        exit 2
    fi
done

mkdir -p -- "$SCRIPT_DIR/best_gemm_data"
stage_count=4
root_id="$(date +%s).$$"

compile_current()
{
    local code_gen_dir="$1"
    cmake -S "$PROJECT_DIR" -B "$BUILD_DIR" \
        -DDEEPSEEK_GEMM_BUILD_TESTS=ON \
        -DMYGEMM_CODE_GEN_DIR="$(cd "$code_gen_dir" && pwd)" \
        -DCMAKE_CUDA_COMPILER="$NVCC_COMPILER" \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD_DIR" --target test_my_gemm -j "$JOBS"
}

generate_and_filter()
{
    local k="$1" stage="$2" config_file="$3" template_file="$4"
    local code_gen_dir="$5" asm_dir="$6" asm_file="$7"
    local -a args=(gen-func --k "$k")
    if [[ "$stage" != base ]]; then
        args+=(--config-file "$config_file" "--enable-opt-$stage")
    fi

    "${TOOLKIT[@]}" "${args[@]}" | grep '^template' > "$template_file"
    if [[ ! -s "$template_file" ]]; then
        echo "No candidates generated for K=$k stage=$stage" >&2
        return 1
    fi

    rm -rf -- "$code_gen_dir"
    mkdir -p -- "$code_gen_dir"
    "${TOOLKIT[@]}" split --lines-per-file=1 --template-file "$template_file" --code-gen-dir "$code_gen_dir"
    "${TOOLKIT[@]}" gen-asm --code-dir "$code_gen_dir" --asm-dir "$asm_dir" --output "$asm_file" \
        --nvcc "$NVCC_COMPILER" --jobs "$JOBS" --include "$SCRIPT_DIR/.." "$PROJECT_DIR"
    "${TOOLKIT[@]}" process-asm --asm-data-file "$asm_file" --output "$asm_file.filtered"

    local -a approved=(gen-func --k "$k" --asm-file "$asm_file.filtered")
    if [[ "$stage" != base ]]; then
        approved+=(--config-file "$config_file" "--enable-opt-$stage")
    fi
    "${TOOLKIT[@]}" "${approved[@]}" | grep '^template' > "$template_file.filtered"
    if [[ ! -s "$template_file.filtered" ]]; then
        echo "No ptxas-approved candidates for K=$k stage=$stage" >&2
        return 1
    fi
    mv -- "$template_file.filtered" "$template_file"
    rm -rf -- "$code_gen_dir"
    mkdir -p -- "$code_gen_dir"
    "${TOOLKIT[@]}" split --lines-per-file=1 --template-file "$template_file" --code-gen-dir "$code_gen_dir"
}

run_autotune()
{
    local result_prefix="$1"
    shift
    local -a tune_shapes=("$@")

    for shape in "${tune_shapes[@]}"; do
        read -r n k <<< "$shape"
        result_file="best_gemm_data/${result_prefix}.data.n${n}.k${k}"
        config_file="${result_prefix}_config.data.n${n}.k${k}"
        id="${root_id}.n${n}.k${k}.${result_prefix}"
        local base_candidate_file="tmp.base.${id}"
        template_file="func.data.${id}"
        code_gen_dir="code_gen.${id}"
        asm_dir="asm_dir.${id}"
        asm_file="asm.data.${id}"
        echo "Start to tune ${shape}. Results will be saved to ${result_file}."

        local base_topk=60
        local base_start base_end base_elapsed
        base_start="$(date +%s)"
        echo -e "[autotune] K=${k} N=${n}\tbase start"
        generate_and_filter "$k" base "" "$template_file" "$code_gen_dir" "$asm_dir" "$asm_file"
        compile_current "$code_gen_dir"
        local -a test_args=(4 "$n" "$k" "$base_topk")
        if [[ -n ${MYGEMM_M_VALUES:-} ]]; then test_args+=("$MYGEMM_M_VALUES"); fi
        "$BUILD_DIR/mygemm/test_my_gemm" "${test_args[@]}" 2>&1 | tee "$base_candidate_file"
        grep -q '^INT8 Dispatch:' "$base_candidate_file"
        mv -- "$base_candidate_file" "$result_file"
        base_end="$(date +%s)"
        base_elapsed=$((base_end - base_start))
        echo -e "[autotune] K=${k} N=${n}\tbase done\t${base_elapsed}s"

        for stage in $(seq 1 "$stage_count"); do
            local stage_start stage_end stage_elapsed stage_result_file merged_result_file stage_topk
            stage_start="$(date +%s)"
            echo -e "[autotune] K=${k} N=${n}\tstage=${stage}/${stage_count} start"
            stage_result_file="stage_result.${id}.${stage}"
            merged_result_file="merged_result.${id}.${stage}"
            case "$stage" in
                1|2) stage_topk=30 ;;
                3|4) stage_topk=10 ;;
            esac

            "${TOOLKIT[@]}" dump "$result_file" 60 | grep '^INT8 Dispatch' | awk -F '[=,]' '{print $2}' | sort -u > "$config_file"
            generate_and_filter "$k" "$stage" "$config_file" "$template_file" "$code_gen_dir" "$asm_dir" "$asm_file"
            compile_current "$code_gen_dir"
            test_args=(4 "$n" "$k" "$stage_topk")
            if [[ -n ${MYGEMM_M_VALUES:-} ]]; then test_args+=("$MYGEMM_M_VALUES"); fi
            "$BUILD_DIR/mygemm/test_my_gemm" "${test_args[@]}" 2>&1 | tee "$stage_result_file"
            grep -q '^INT8 Dispatch:' "$stage_result_file"
            cat "$result_file" "$stage_result_file" > "$merged_result_file"
            "${TOOLKIT[@]}" dump "$merged_result_file" 60 | grep '^INT8 Dispatch' > "$result_file.tmp"
            mv -- "$result_file.tmp" "$result_file"
            stage_end="$(date +%s)"
            stage_elapsed=$((stage_end - stage_start))
            echo -e "[autotune] K=${k} N=${n}\tstage=${stage}/${stage_count} done\t${stage_elapsed}s"
        done

        "${TOOLKIT[@]}" dump "$result_file" 1 | grep '^INT8 Dispatch' > "$result_file.tmp"
        mv -- "$result_file.tmp" "$result_file"
        if [[ "$KEEP_AUTOTUNE_TMP" != 1 ]]; then
            rm -rf -- "$code_gen_dir" "$asm_dir"
            rm -f -- "$template_file" "$template_file.filtered" "$asm_file" "$asm_file.filtered" "$config_file"
            for stage in $(seq 1 "$stage_count"); do
                rm -f -- "tmp.${stage}" "stage_result.${id}.${stage}" "merged_result.${id}.${stage}"
            done
        fi
    done
}

run_autotune best_gemm "${shapes[@]}"

best_map_tmp="best_gemm.data.tmp.$$"
code_gen_publish="../code_gen.publish.$$"
code_gen_backup="../code_gen.previous.$$"
trap 'rm -rf -- "$code_gen_publish"; rm -f -- "$best_map_tmp"' EXIT
"${TOOLKIT[@]}" gen-func > func.data
bash "$SCRIPT_DIR/gen_best_gemm_func.sh" >> func.data
bash "$SCRIPT_DIR/gen_best_gemm_map.sh" > "$best_map_tmp"
if [[ ! -s "$best_map_tmp" ]]; then
    echo "Best GEMM map generation produced an empty file; keeping existing outputs." >&2
    exit 1
fi
rm -rf -- "$code_gen_publish" "$code_gen_backup"
mkdir -p -- "$code_gen_publish"
if [[ -d ../code_gen ]]; then cp -a -- ../code_gen/. "$code_gen_publish/"; fi
"${TOOLKIT[@]}" split --lines-per-file=1 --template-file func.data --code-gen-dir "$code_gen_publish" --best-map "$best_map_tmp"
if [[ ! -s "$code_gen_publish/init_dispatcher.cpp" || ! -s "$code_gen_publish/init_best_gemm.cpp" ]]; then
    echo "Final code generation is incomplete; keeping existing outputs." >&2
    exit 1
fi
if [[ -d ../code_gen ]]; then mv -- ../code_gen "$code_gen_backup"; fi
if ! mv -- "$code_gen_publish" ../code_gen; then
    if [[ -d "$code_gen_backup" ]]; then mv -- "$code_gen_backup" ../code_gen; fi
    echo "Could not publish final code_gen; restored previous output." >&2
    exit 1
fi
if ! mv -f -- "$best_map_tmp" best_gemm.data; then
    rm -rf -- ../code_gen
    if [[ -d "$code_gen_backup" ]]; then mv -- "$code_gen_backup" ../code_gen; fi
    echo "Could not publish final best_gemm.data; restored previous code_gen." >&2
    exit 1
fi
rm -rf -- "$code_gen_backup"
trap - EXIT
printf 'Autotune completed. Rebuild test_my_gemm from the project root to use the final best map.\n'
