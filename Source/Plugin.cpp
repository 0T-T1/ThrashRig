#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;
static const int numKnobs = 9;
static const char* ids[numKnobs]   = { "input","gate","gain","bass","mid","treble","presence","delay","level" };
static const char* names[numKnobs] = { "Input dB","Gate dB","Gain","Bass dB","Mid dB","Treble dB","Presence dB","Delay","Level dB" };

struct Profile { const char* name; float v[numKnobs]; };
// Starting points tuned by guesswork for humbuckers: adjust by ear.
static const Profile profiles[] = {
    { "Peace Sells - Mustaine",   { 0, -55, 6.0f,  2, -2, 3, 3, 0.00f, -12 } },
    { "Peace Sells - Poland",     { 0, -58, 5.5f,  1,  2, 2, 2, 0.20f, -12 } },
    { "Rust in Peace - Mustaine", { 0, -52, 7.0f,  2, -4, 3, 4, 0.00f, -12 } },
    { "Rust in Peace - Friedman", { 0, -60, 6.5f,  1,  1, 2, 3, 0.22f, -12 } },
    { "Countdown - Mustaine",     { 0, -52, 6.5f,  4, -1, 2, 3, 0.00f, -12 } },
    { "Countdown - Friedman",     { 0, -60, 6.0f,  2,  2, 1, 2, 0.25f, -12 } },
};

class ThrashRig : public juce::AudioProcessor
{
public:
    ThrashRig() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo(), true)
                                                   .withOutput ("Out", juce::AudioChannelSet::stereo(), true)),
                  state (*this, nullptr, "STATE", layout()) {}

    static APVTS::ParameterLayout layout()
    {
        APVTS::ParameterLayout l;
        const float lo[] = { -18,-80, 0,-12,-12,-12,-12, 0,-40 };
        const float hi[] = {  18,-30,10, 12, 12, 12, 12, 1,  6 };
        for (int i = 0; i < numKnobs; ++i)
            l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { ids[i], 1 }, names[i],
                   juce::NormalisableRange<float> (lo[i], hi[i], 0.01f), profiles[2].v[i]));
        return l;
    }

    float get (int i) const { return state.getRawParameterValue (ids[i])->load(); }

    void prepareToPlay (double sampleRate, int block) override
    {
        sr = sampleRate; maxBlock = juce::jmax (1, block);
        os.initProcessing ((size_t) maxBlock); os.reset();
        setLatencySamples ((int) os.getLatencyInSamples());
        cab.prepare ({ sr, (juce::uint32) maxBlock, 1 });
        for (auto* f : { &tight, &interHp, &fizz, &bass, &mid, &treble, &pres, &cabHp, &cabPeak, &cabLp1, &cabLp2 })
        { f->coefficients = new juce::dsp::IIR::Coefficients<float> (1, 0, 0, 1, 0, 0); f->reset(); }
        delayBuf.assign ((size_t) (sr * 0.38), 0.0f); delayPos = 0; env = 0; gateGain = 0;
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        auto in = b.getMainInputChannelSet(), out = b.getMainOutputChannelSet();
        return (in == juce::AudioChannelSet::mono() || in == juce::AudioChannelSet::stereo())
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        if (buffer.getNumChannels() == 0) return;
        for (int start = 0; start < buffer.getNumSamples(); start += maxBlock)
            processChunk (buffer.getWritePointer (0) + start, juce::jmin (maxBlock, buffer.getNumSamples() - start));
        for (int c = 1; c < buffer.getNumChannels(); ++c)
            buffer.copyFrom (c, 0, buffer, 0, 0, buffer.getNumSamples());
    }

    void processChunk (float* x, int n)
    {
        using C = juce::dsp::IIR::ArrayCoefficients<float>;
        const double hr = sr * 4.0;
        auto db = [] (float d) { return juce::Decibels::decibelsToGain (d); };
        *tight.coefficients   = C::makeHighPass (sr, 180.0f);
        *interHp.coefficients = C::makeHighPass (hr, 120.0f);
        *fizz.coefficients    = C::makeLowPass (hr, 9000.0f);
        *bass.coefficients    = C::makeLowShelf (sr, 120.0f, 0.7f, db (get (3)));
        *mid.coefficients     = C::makePeakFilter (sr, 650.0f, 0.8f, db (get (4)));
        *treble.coefficients  = C::makeHighShelf (sr, 2500.0f, 0.7f, db (get (5)));
        *pres.coefficients    = C::makePeakFilter (sr, 3800.0f, 1.0f, db (get (6)));
        *cabHp.coefficients   = C::makeHighPass (sr, 80.0f);
        *cabPeak.coefficients = C::makePeakFilter (sr, 2200.0f, 1.2f, db (3.0f));
        *cabLp1.coefficients  = C::makeLowPass (sr, 5200.0f, 0.8f);
        *cabLp2.coefficients  = C::makeLowPass (sr, 6500.0f, 0.7f);

        const float inGain = db (get (0)), threshold = db (get (1));
        const float release = std::exp (-1.0f / (float) (0.03 * sr));
        const float smooth  = std::exp (-1.0f / (float) (0.004 * sr));
        for (int i = 0; i < n; ++i)
        {
            float s = x[i] * inGain;
            env = juce::jmax (std::abs (s), env * release);
            gateGain = smooth * gateGain + (1.0f - smooth) * (env > threshold ? 1.0f : 0.0f);
            x[i] = tight.processSample (s * gateGain);
        }

        float* ch[] = { x };
        juce::dsp::AudioBlock<float> block (ch, 1, (size_t) n);
        auto up = os.processSamplesUp (block);
        auto* u = up.getChannelPointer (0);
        const float drive = db (10.0f + get (2) * 3.0f);
        for (size_t i = 0; i < up.getNumSamples(); ++i)
        {
            float a = std::tanh (u[i] * drive);
            a = interHp.processSample (a);
            a = std::tanh (a * 4.0f + 0.15f) - std::tanh (0.15f);
            u[i] = fizz.processSample (a);
        }
        os.processSamplesDown (block);

        for (int i = 0; i < n; ++i)
            x[i] = pres.processSample (treble.processSample (mid.processSample (bass.processSample (x[i]))));

        if (irLoaded.load())
        {
            juce::dsp::ProcessContextReplacing<float> ctx (block);
            cab.process (ctx);
        }
        else
            for (int i = 0; i < n; ++i)
                x[i] = cabLp2.processSample (cabLp1.processSample (cabPeak.processSample (cabHp.processSample (x[i]))));

        const float mix = get (7), level = db (get (8));
        for (int i = 0; i < n; ++i)
        {
            const float echo = delayBuf[delayPos];
            delayBuf[delayPos] = x[i] + echo * 0.35f;
            delayPos = (delayPos + 1) % delayBuf.size();
            x[i] = (x[i] + echo * mix) * level;
        }
    }

    void loadIR (const juce::File& f)
    {
        if (! f.existsAsFile()) return;
        cab.loadImpulseResponse (f, juce::dsp::Convolution::Stereo::no, juce::dsp::Convolution::Trim::yes, 0);
        state.state.setProperty ("ir", f.getFullPathName(), nullptr);
        irLoaded = true;
    }

    void applyProfile (int p)
    {
        for (int i = 0; i < numKnobs; ++i)
        {
            if (i == 0) continue; // keep the player's input level
            auto* param = state.getParameter (ids[i]);
            param->beginChangeGesture();
            param->setValueNotifyingHost (param->convertTo0to1 (profiles[p].v[i]));
            param->endChangeGesture();
        }
        state.state.setProperty ("profile", p, nullptr);
    }

    void getStateInformation (juce::MemoryBlock& d) override
    {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary (*xml, d);
    }
    void setStateInformation (const void* d, int size) override
    {
        if (auto xml = getXmlFromBinary (d, size))
        {
            state.replaceState (juce::ValueTree::fromXml (*xml));
            irLoaded = false;
            const auto path = state.state.getProperty ("ir").toString();
            if (path.isNotEmpty()) loadIR (juce::File (path));
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "ThrashRig"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    APVTS state;

private:
    double sr = 44100; int maxBlock = 512;
    juce::dsp::Oversampling<float> os { 1, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR };
    juce::dsp::IIR::Filter<float> tight, interHp, fizz, bass, mid, treble, pres, cabHp, cabPeak, cabLp1, cabLp2;
    juce::dsp::Convolution cab;
    std::atomic<bool> irLoaded { false };
    std::vector<float> delayBuf; size_t delayPos = 0;
    float env = 0, gateGain = 0;
};

class Editor : public juce::AudioProcessorEditor
{
public:
    explicit Editor (ThrashRig& p) : AudioProcessorEditor (p), rig (p)
    {
        int id = 1;
        for (auto& pr : profiles) box.addItem (pr.name, id++);
        box.setTextWhenNothingSelected ("Choose a profile");
        box.setSelectedId ((int) rig.state.state.getProperty ("profile", -1) + 1, juce::dontSendNotification);
        box.onChange = [this] { if (box.getSelectedId() > 0) rig.applyProfile (box.getSelectedId() - 1); };
        addAndMakeVisible (box);
        ir.onClick = [this]
        {
            chooser = std::make_unique<juce::FileChooser> ("Cab IR", juce::File(), "*.wav");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                  [this] (const juce::FileChooser& c) { rig.loadIR (c.getResult()); });
        };
        addAndMakeVisible (ir);
        for (int i = 0; i < numKnobs; ++i)
        {
            auto& s = knobs[i];
            s.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
            s.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 70, 18);
            addAndMakeVisible (s);
            attach[i] = std::make_unique<APVTS::SliderAttachment> (rig.state, ids[i], s);
            labels[i].setText (names[i], juce::dontSendNotification);
            labels[i].setJustificationType (juce::Justification::centred);
            addAndMakeVisible (labels[i]);
        }
        setSize (550, 320);
    }
    void paint (juce::Graphics& g) override { g.fillAll (juce::Colour (0xff17191c)); }
    void resized() override
    {
        box.setBounds (15, 15, 380, 30); ir.setBounds (405, 15, 130, 30);
        for (int i = 0; i < numKnobs; ++i)
        {
            const int cx = 15 + (i % 5) * 104, cy = 60 + (i / 5) * 125;
            labels[i].setBounds (cx, cy, 104, 20);
            knobs[i].setBounds (cx, cy + 20, 104, 95);
        }
    }
private:
    ThrashRig& rig;
    juce::ComboBox box;
    juce::TextButton ir { "Load cab IR" };
    juce::Slider knobs[numKnobs];
    juce::Label labels[numKnobs];
    std::unique_ptr<APVTS::SliderAttachment> attach[numKnobs];
    std::unique_ptr<juce::FileChooser> chooser;
};

juce::AudioProcessorEditor* ThrashRig::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new ThrashRig(); }
