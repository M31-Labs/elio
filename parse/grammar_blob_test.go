package parse

import (
	"bytes"
	"testing"

	"github.com/odvcencio/gotreesitter/grammargen"
	"github.com/odvcencio/gotreesitter/taproot"

	"m31labs.dev/elio/grammar"
	"m31labs.dev/elio/ir"
)

func TestGrammarBinIsCurrent(t *testing.T) {
	_, fresh, err := grammargen.GenerateLanguageAndBlob(grammar.ElioGrammar())
	if err != nil {
		t.Fatalf("GenerateLanguageAndBlob: %v", err)
	}
	if !bytes.Equal(fresh, grammarBlob) {
		t.Fatalf("grammar.bin is stale (embedded %d bytes, regenerated %d bytes); run `go generate ./...`",
			len(grammarBlob), len(fresh))
	}
}

func TestEmbeddedGrammarBlobParses(t *testing.T) {
	if len(grammarBlob) == 0 {
		t.Fatal("grammar.bin embed is empty")
	}
	src := []byte("@workgroup(64) kernel main(gid: x) {\n  let record = input[i];\n}\n")
	root, _, err := taproot.ParseFromBlob("elio-blob-test", grammarBlob, nil, src)
	if err != nil {
		t.Fatalf("ParseFromBlob: %v", err)
	}
	if root == nil || root.HasError() {
		t.Fatalf("embedded grammar parse failed")
	}
}

func TestEmbeddedGrammarParsesCommentsInsideExpressions(t *testing.T) {
	source := "@workgroup(64) kernel main(gid: x) {\r\n" +
		"    let value = min(8u / // keep division\r\n" +
		"        2u, /* keep second argument */ 3u);\r\n" +
		"}\r\n"
	module, err := Parse(source)
	if err != nil || len(module.Kernels) != 1 || len(module.Kernels[0].Body) != 1 {
		t.Fatalf("comments broke the expression: %+v, %v", module, err)
	}
	stmt, ok := module.Kernels[0].Body[0].(ir.Let)
	if !ok {
		t.Fatalf("statement = %#v, want a let", module.Kernels[0].Body[0])
	}
	call, ok := stmt.Value.(ir.Call)
	if !ok || call.Func != "min" || len(call.Args) != 2 {
		t.Fatalf("initializer = %#v, want min with two arguments", stmt.Value)
	}
	if div, ok := call.Args[0].(ir.Binary); !ok || div.Op != "/" {
		t.Fatalf("first argument = %#v, want division", call.Args[0])
	}
	if _, err := Parse(source + "/* unterminated"); err == nil {
		t.Fatal("unterminated block comment was accepted")
	}
}
