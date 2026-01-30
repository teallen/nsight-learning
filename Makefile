NVCC = nvcc
NVCC_FLAGS = -O3 -arch=sm_70 -lineinfo -std=c++14
LDFLAGS = -lnvToolsExt

TARGET = matrix_mul
SRC = matrix_mul.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET) report.nsys-rep report.ncu-rep
