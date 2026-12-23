import os
import platform
import psutil  # 설치 필요: pip install psutil


def check_system_environment():
    print("=== 1. OS 및 환경 변수 체크 ===")
    print(f"OS 정보: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python 버전: {platform.python_version()}")
    print(f"현재 작업 경로: {os.getcwd()}")
    # 특정 환경 변수 조회 (없을 경우 기본값 반환)
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '설정 안 됨')}")
    print(f"VIRTUAL_ENV: {os.environ.get('VIRTUAL_ENV', '가상환경 미활성화')}")

    print("\n=== 2. CPU 및 메모리 체크 ===")
    print(f"물리 CPU 코어 수: {psutil.cpu_count(logical=False)}")
    print(f"논리 CPU 스레드 수: {psutil.cpu_count(logical=True)}")
    print(f"현재 CPU 사용률: {psutil.cpu_percent(interval=0.5)}%")

    mem = psutil.virtual_memory()
    print(f"RAM 용량: {mem.used / (1024 ** 3):.2f}GB / {mem.total / (1024 ** 3):.2f}GB ({mem.percent}%)")

    print("\n=== 3. GPU (CUDA) 체크 ===")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"CUDA 사용 가능 여부: {cuda_available}")
        if cuda_available:
            device_count = torch.cuda.device_count()
            print(f"사용 가능한 GPU 개수: {device_count}")
            for i in range(device_count):
                print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"현재 할당된 디바이스: {torch.device('cuda')}")
        else:
            print("현재 할당된 디바이스: cpu")
    except ImportError:
        print("PyTorch가 설치되어 있지 않아 GPU(CUDA) 상태를 건너뜁니다.")
    mem = psutil.virtual_memory()
        print(f"RAM 용량: {mem.used / (1024 ** 3):.2f}GB / {mem.total / (1024 ** 3):.2f}GB ({mem.percent}%)")


    except ImportError:
        print("PyTorch가 설치되어 있지 않아 GPU(CUDA) 상태를 건너뜁니다.")



