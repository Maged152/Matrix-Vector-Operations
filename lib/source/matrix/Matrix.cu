#include "matrix_vector_op.hpp"
#include "memory.hpp"
#include <curand_kernel.h>
#include <utility>


namespace qlm
{
    // Default constructor
	Matrix::Matrix()
	{}

	// Parameterized constructor
	Matrix::Matrix(int rows, int columns, const int _stride)
	{
		Alloc(rows, columns, _stride);
	}

	// Copy constructor
	Matrix::Matrix(const Matrix& other)
	{
		if (other.data != nullptr && other.rows > 0 && other.columns > 0)
		{
			Alloc(other.rows, other.columns, other.stride);
			try
			{
				CopyMemory(data, other.data, static_cast<std::size_t>(stride) * rows, MemType::GPU, MemType::GPU);
			}
			catch (...)
			{
				FreeMemory(data, MemType::GPU);
				rows = columns = stride = 0;
				throw;
			}
		}
	}

	// Move constructor
	Matrix::Matrix(Matrix&& other) noexcept
		: data(other.data), columns(other.columns), rows(other.rows), stride(other.stride)
	{
		other.data = nullptr;
		other.columns = 0;
		other.rows = 0;
		other.stride = 0;
	}

	// Destructor
	Matrix::~Matrix() 
	{
		FreeMemory(data, MemType::GPU);
		rows = columns = stride = 0;
	}

	// Copy assignment
	Matrix& Matrix::operator=(const Matrix& other)
	{
		if (this != &other)
		{
			Matrix copy(other);
			*this = std::move(copy);
		}
		return *this;
	}

	// Move assignment
	Matrix& Matrix::operator=(Matrix&& other) noexcept
	{
		if (this != &other)
		{
			FreeMemory(data, MemType::GPU);
			data = other.data;
			columns = other.columns;
			rows = other.rows;
			stride = other.stride;
			other.data = nullptr;
			other.columns = 0;
			other.rows = 0;
			other.stride = 0;
		}
		return *this;
	}

	// Setter for individual element (host to device)
	void Matrix::Set(int row, int col, float value) 
	{
		if (row >= 0 && row < rows && col >= 0 && col < columns)
		{
			CopyMemory(&data[row * stride + col], &value, 1, MemType::GPU, MemType::CPU);
		}
	}

	// Getter for individual element
	float Matrix::Get(int row, int col) const 
	{
        float value = -1.0f; 
		if (row >= 0 && row < rows && col >= 0 && col < columns)
		{
			CopyMemory(&value, &data[row * stride + col], 1, MemType::CPU, MemType::GPU);
		}
		return value;
	}

	// Getter for columns
	int Matrix::Columns() const
	{
		return columns;
	}

	// Getter for rows
	int Matrix::Rows() const
	{
		return rows;
	}

    int Matrix::Stride() const
	{
		return stride;
	}

    void Matrix::Alloc(const int rows, const int columns, const int stride)
    {
        if (data != nullptr)
        {
            FreeMemory(data, MemType::GPU);
            data = nullptr;
        }

        this->rows = 0;
        this->columns = 0;
        this->stride = 0;

        if (rows > 0 && columns > 0)
        {
            this->stride = (stride > 0 && stride >= columns) ? stride : columns;
            data = AllocMemory(static_cast<std::size_t>(rows) * this->stride, MemType::GPU);
            this->rows = rows;
            this->columns = columns;
        }
    }
    
    void Matrix::FromCPU(const float* src, const int num_rows, const int num_stride)
    {
		if (rows != num_rows || stride != num_stride || data == nullptr)
        	Alloc(num_rows, num_stride, num_stride);

		CopyMemory(data, src, static_cast<std::size_t>(rows) * num_stride, MemType::GPU, MemType::CPU);
    }
    
	void Matrix::ToCPU(float* dst, const int rows, const int num_stride) const
    {
        if (dst != nullptr && data != nullptr)
        {
			CopyMemory(dst, data, static_cast<std::size_t>(rows) * num_stride, MemType::CPU, MemType::GPU);
        }
    }
}