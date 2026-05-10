use metal::*;
use pyo3::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use std::mem;

// Вбудовуємо код на C++ (Metal) у наш Rust бінарник
const SHADER_SRC: &str = include_str!("shaders.metal");

#[pyfunction]
fn add_vectors_gpu(data_a: Vec<f32>, data_b: Vec<f32>) -> PyResult<Vec<f32>> {
    if data_a.len() != data_b.len() {
        return Err(PyRuntimeError::new_err("Масиви мають бути однакової довжини"));
    }
    
    let count = data_a.len();
    let size = (count * mem::size_of::<f32>()) as u64;

    // 1. Отримуємо доступ до Apple Silicon GPU (M1/M2/M3)
    let device = Device::system_default()
        .ok_or_else(|| PyRuntimeError::new_err("GPU не знайдено!"))?;

    // 2. Компілюємо шейдер "на льоту"
    let options = CompileOptions::new();
    let library = device.new_library_with_source(SHADER_SRC, &options)
        .map_err(|e| PyRuntimeError::new_err(format!("Помилка компіляції шейдера: {}", e)))?;
        
    let kernel = library.get_function("vector_add", None)
        .map_err(|e| PyRuntimeError::new_err(format!("Функція не знайдена: {}", e)))?;

    let pipeline_state = device.new_compute_pipeline_state_with_function(&kernel)
        .map_err(|e| PyRuntimeError::new_err(format!("Помилка пайплайну: {}", e)))?;

    // 3. Виділяємо спільну пам'ять (Shared Memory) для CPU та GPU
    let buffer_a = device.new_buffer_with_data(
        data_a.as_ptr() as *const _,
        size,
        MTLResourceOptions::StorageModeShared,
    );
    let buffer_b = device.new_buffer_with_data(
        data_b.as_ptr() as *const _,
        size,
        MTLResourceOptions::StorageModeShared,
    );
    let buffer_c = device.new_buffer(
        size,
        MTLResourceOptions::StorageModeShared,
    );

    // 4. Формуємо чергу команд для відеокарти
    let command_queue = device.new_command_queue();
    let command_buffer = command_queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();

    encoder.set_compute_pipeline_state(&pipeline_state);
    encoder.set_buffer(0, Some(&buffer_a), 0);
    encoder.set_buffer(1, Some(&buffer_b), 0);
    encoder.set_buffer(2, Some(&buffer_c), 0);

    // 5. Вказуємо GPU розпаралелити задачу на всі елементи масиву
    let grid_size = MTLSize { width: count as u64, height: 1, depth: 1 };
    
    let thread_group_width = pipeline_state.max_total_threads_per_threadgroup();
    let thread_group_size = MTLSize {
        width: thread_group_width,
        height: 1,
        depth: 1,
    };
    
    encoder.dispatch_threads(grid_size, thread_group_size);
    encoder.end_encoding();

    // 6. Відправляємо на виконання і чекаємо
    command_buffer.commit();
    command_buffer.wait_until_completed();

    // 7. Читаємо результат з пам'яті відеокарти назад у Python-список
    let result_ptr = buffer_c.contents() as *const f32;
    let results = unsafe { std::slice::from_raw_parts(result_ptr, count) }.to_vec();

    Ok(results)
}

// Експортуємо функцію в Python
#[pymodule]
fn metal_compute(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(add_vectors_gpu, m)?)?;
    Ok(())
}
