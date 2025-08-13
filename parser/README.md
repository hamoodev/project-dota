# Dota Go Application

A simple Go application with HTTP server functionality.

## Getting Started

### Prerequisites
- Go 1.21 or higher

### Installation
1. Clone this repository
2. Navigate to the project directory
3. Run the application:
   ```bash
   go run main.go
   ```

### Usage
The application starts an HTTP server on port 8080 with the following endpoints:

- `GET /` - Home page with request information
- `GET /health` - Health check endpoint

### Development
To build the application:
```bash
go build -o app main.go
```

To run tests:
```bash
go test ./...
```

### Project Structure
```
.
├── main.go          # Main application entry point
├── go.mod           # Go module file
└── README.md        # This file
``` 