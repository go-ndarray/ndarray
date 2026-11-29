module github.com/go-ndarray/ndarray/bench

go 1.27.3

require (
	github.com/go-ndarray/ndarray v0.0.0
	github.com/go-scikit/refbench v0.3.0
)

require (
	github.com/go-blas/blas v0.2.1 // indirect
	github.com/go-fft/fft v0.29.0 // indirect
	github.com/go-fleettools/fleettools v0.81.0 // indirect
	github.com/go-simd/floats v0.42.0 // indirect
	github.com/inconshreveable/mousetrap v1.1.0 // indirect
	github.com/spf13/cobra v1.10.2 // indirect
	github.com/spf13/pflag v1.0.10 // indirect
	golang.org/x/mod v0.42.0 // indirect
	golang.org/x/sys v0.49.0 // indirect
	golang.org/x/tools v0.52.0 // indirect
)

replace github.com/go-ndarray/ndarray => ../

tool github.com/go-fleettools/fleettools/cmd/covblocks
