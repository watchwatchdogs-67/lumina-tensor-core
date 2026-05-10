import time
import metal_compute # Наш кастомний модуль з доступом до GPU!

def python_vector_add(list_a, list_b):
    # Як працює стандартний Python: повільно, цикл за циклом на одному ядрі CPU.
    return [a + b for a, b in zip(list_a, list_b)]

if __name__ == "__main__":
    COUNT = 10_000_000
    print(f"🔄 Підготовка: Генеруємо {COUNT} чисел (може зайняти секунду)...")
    
    list_a = [float(i) for i in range(COUNT)]
    list_b = [float(i * 2) for i in range(COUNT)]
    
    print("\n📊 Запуск бенчмарку (Обчислення на 10 мільйонів операцій):")
    
    # 1. Запуск чистого Python
    print("\n⏳ Запускаю чистий Python (CPU, 1 потік)...")
    start = time.time()
    py_result = python_vector_add(list_a, list_b)
    py_time = time.time() - start
    print(f"👉 [Python] Час: {py_time:.2f} секунд")
    print(f"   Перевірка останнього елемента: {py_result[-1]}")
    
    # 2. Запуск на Apple Silicon GPU (через Rust)
    print("\n🚀 Запускаю Metal Compute Engine (Твоя відеокарта працює на повну)...")
    start = time.time()
    rs_result = metal_compute.add_vectors_gpu(list_a, list_b)
    rs_time = time.time() - start
    print(f"👉 [Metal GPU] Час: {rs_time:.2f} секунд")
    print(f"   Перевірка останнього елемента: {rs_result[-1]}")
    
    speedup = py_time / rs_time if rs_time > 0 else float('inf')
    print(f"\n🔥 ШОКУЮЧИЙ РЕЗУЛЬТАТ:")
    print(f"Обчислення масиву на відеокарті Mac виявилося швидшим у {speedup:.1f} разів!")
    print(f"(І це враховуючи час на виділення пам'яті між Python та GPU!)")
