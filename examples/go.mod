module m31labs.dev/elio/examples

go 1.26.11

require (
	m31labs.dev/elio v0.0.0
	m31labs.dev/elio/adapter/gosx v0.0.0
	m31labs.dev/eos v0.2.0
	m31labs.dev/gosx v0.61.0
	m31labs.dev/selena v0.6.1
	m31labs.dev/selena/adapter/gosx v0.6.1
)

require (
	github.com/klauspost/cpuid/v2 v2.4.1 // indirect
	github.com/odvcencio/gotreesitter v0.59.0 // indirect
	golang.org/x/sys v0.48.0 // indirect
	lukechampine.com/blake3 v1.4.1 // indirect
	m31labs.dev/mll v0.1.0 // indirect
	m31labs.dev/prism v0.1.3 // indirect
	m31labs.dev/turboquant v0.3.0 // indirect
)

replace m31labs.dev/elio => ../

replace m31labs.dev/elio/adapter/gosx => ../adapter/gosx
