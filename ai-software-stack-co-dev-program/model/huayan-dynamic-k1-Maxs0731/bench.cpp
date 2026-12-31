// Reuse one K1 session across variable-length utterances. No audio or text data needed.
#include <onnxruntime_ep_spacemit_env.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <sys/resource.h>

using namespace std;
namespace fs = std::filesystem;
using Clock = chrono::steady_clock;
struct Case { float scale; vector<int64_t> ids; };
static double ms(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now()-t).count();
}
static string dims(const vector<int64_t>& v) {
    string s;
    for(auto x:v) s += (s.empty() ? "" : "x") + to_string(x);
    return s;
}
static long temp(int i) {
    long n = -1;
    ifstream("/sys/class/thermal/thermal_zone"+to_string(i)+"/temp") >> n;
    return n;
}

int main(int argc, char** argv) try {
    if (argc!=10) throw runtime_error("bench model inputs.txt out cpu|ep|fixed threads warmups repeats order trace0or1");
    fs::path dir(argv[3]);
    string mode(argv[4]), order(argv[8]);
    const int threads=stoi(argv[5]), warm=stoi(argv[6]), reps=stoi(argv[7]);
    bool trace=stoi(argv[9])!=0;
    if (threads<1 || threads>8 || warm<0 || reps<1 || order.empty()) throw runtime_error("invalid run");
    if (mode!="cpu" && mode!="ep" && mode!="fixed") throw runtime_error("invalid mode");
    map<char,Case> cases;
    ifstream input(argv[2]);
    char k; int n; float scale;
    while(input>>k>>scale>>n) {
        if(n<1 || n>8192) throw runtime_error("bad input length");
        Case c{scale, vector<int64_t>(n)};
        for(auto& v:c.ids) if(!(input>>v)) throw runtime_error("missing ID");
        cases[k]=c;
    }
    for(auto c:order) if(!cases.count(c)) throw runtime_error("missing case");
    if(!fs::create_directories(dir)) throw runtime_error("choose fresh output path");
    ofstream raw(dir/"runs.csv");
    raw.exceptions(ios::badbit|ios::failbit);
    raw<<"mode,threads,phase,round,step,case_id,ids,scale,shape,samples,ms,rtf,temp0_mC,temp1_mC,rss_peak_KiB\n";
    raw<<fixed<<setprecision(6);
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"huayan");
    Ort::SessionOptions opts;
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL).SetIntraOpNumThreads(threads).SetInterOpNumThreads(1);
    opts.AddConfigEntry("session.intra_op.allow_spinning","0");
    opts.AddConfigEntry("session.inter_op.allow_spinning","0");
    opts.AddConfigEntry("session.qdqisint8allowed","1");
    opts.AddConfigEntry("optimization.disable_specified_optimizers","WeightBiasQuantization");
    if(trace) opts.EnableProfiling((dir/"ort").c_str());
    if(mode!="cpu"){
        spacemit::RegisterSpacemiTEpLibrary(env);
        unordered_map<string,string> p{{"SPACEMIT_EP_IMPL_BACKEND","default"},
          {"SPACEMIT_EP_INTRA_THREAD_NUM",to_string(threads)},{"SPACEMIT_EP_INTER_THREAD_NUM","1"}};
        if(mode=="fixed") p["SPACEMIT_EP_DISABLE_QUICK_GELU"]="1";
        spacemit::AppendSpacemiTEpToSessionOptions(env,opts,p);
    }
    cout<<"ORT="<<OrtGetApiBase()->GetVersionString()<<" EP_SDK="<<SpaceMITPROVIDER_VERSION
        <<" mode="<<mode<<" threads="<<threads<<" order="<<order<<" warmup="<<warm<<" iterations="<<reps<<" trace="<<trace<<endl;
    auto t0=Clock::now();
    Ort::Session s(env,argv[1],opts);
    cout<<"load_ms="<<ms(t0)<<endl;
    auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Ort::AllocatorWithDefaultOptions allocator;
    vector<string> outs;
    for(size_t j=0;j<s.GetOutputCount();++j) outs.emplace_back(s.GetOutputNameAllocated(j,allocator).get());
    vector<const char*> output_names;
    for(auto& a:outs) output_names.push_back(a.c_str());
    const char *input_names[]={"input","input_lengths","scales"};
    const int64_t one[]={1},three[]={3};
    for(int r=-warm;r<reps;++r) for(size_t i=0;i<order.size();++i) {
        char id=order[i]; auto& a=cases.at(id);
        int64_t len=a.ids.size(),shape[]={1,len};
        float scales[]={0.f,a.scale,0.f};
        Ort::Value ins[]={
            Ort::Value::CreateTensor<int64_t>(mem,a.ids.data(),len,shape,2),
            Ort::Value::CreateTensor<int64_t>(mem,&len,1,one,1),
            Ort::Value::CreateTensor<float>(mem,scales,3,three,1)};
        Ort::RunOptions ro;
        const auto start=Clock::now();
        auto result=s.Run(ro,input_names,ins,3,output_names.data(),output_names.size());
        const double elapsed=ms(start);
        string prefix=to_string(r)+"_"+to_string(i)+"_"+id;
        size_t samples=0;
        for(size_t j=0;j<result.size();++j) {
            auto info=result[j].GetTensorTypeAndShapeInfo();
            if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw runtime_error("not FP32");
            size_t count=info.GetElementCount();
            const float *data=result[j].GetTensorData<float>();
            if(!count) throw runtime_error("empty output");
            for(size_t a=0;a<count;++a) if(!isfinite(data[a])) throw runtime_error("non-finite");
            if(j==0) samples=count;
            ofstream out(dir/(prefix+"_"+to_string(j)+".f32"),ios::binary);
            out.exceptions(ios::badbit|ios::failbit);
            out.write(reinterpret_cast<const char*>(data),count*sizeof(float)); out.close();
        }
        struct rusage ru{}; getrusage(RUSAGE_SELF,&ru);
        raw<<mode<<","<<threads<<","<<(r<0?"warmup":"measure")<<","<<r<<","<<i<<","<<id<<","<<len<<","<<a.scale<<","
           <<dims(result[0].GetTensorTypeAndShapeInfo().GetShape())<<","<<samples<<","<<elapsed<<","<<elapsed*16/samples
           <<","<<temp(0)<<","<<temp(1)<<","<<ru.ru_maxrss<<endl;
        cout<<prefix<<" samples="<<samples<<" ms="<<elapsed<<endl;
    }
    if(trace) cout<<"profile="<<s.EndProfilingAllocated(allocator).get()<<endl;
    return 0;
} catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}
