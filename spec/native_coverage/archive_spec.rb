# frozen_string_literal: true

require_relative 'fixtures'

describe NativeCoverage::Archive do
  let(:directory) { Dir.mktmpdir('coverage-archive') }
  let(:archive) { File.join(directory, 'report.zip') }
  let(:destination) { File.join(directory, 'extracted') }

  before { FileUtils.mkdir_p(destination) }
  after { FileUtils.remove_entry(directory) }

  def write_zip(files)
    Zip::File.open(archive, create: true) do |zip|
      files.each { |name, data| zip.get_output_stream(name) { |stream| stream.write(data) } }
    end
  end

  it 'extracts a valid HTML report with working CSS links' do
    write_zip('index.html' => '<link href="index.css">', 'index.css' => 'body {}')

    described_class.new(archive, {}).extract(destination)

    expect(File.read(File.join(destination, 'index.css'))).to eq 'body {}'
  end

  it 'checks the GitHub digest before extracting', :aggregate_failures do
    write_zip('index.html' => 'report')

    expect { described_class.new(archive, { 'digest' => 'sha256:wrong' }).extract(destination) }
      .to raise_error(NativeCoverage::Error, /digest mismatch/)
    expect(Dir.children(destination)).to be_empty
  end

  ['../escape', 'directory/file', '..'].each do |name|
    it "rejects unsafe member #{name}", :aggregate_failures do
      write_zip(name => 'invalid')

      expect { described_class.new(archive, {}).extract(destination) }
        .to raise_error(NativeCoverage::Error, /Unsafe/)
      expect(Dir.children(destination)).to be_empty
    end
  end

  it 'rejects missing report assets' do
    write_zip('index.html' => '<link href="missing.css">')

    expect { described_class.new(archive, {}).extract(destination) }
      .to raise_error(NativeCoverage::Error, /Broken/)
  end

  it 'rejects archives exceeding the member count limit' do
    write_zip((1..1001).to_h { |number| ["#{number}.txt", ''] })

    expect { described_class.new(archive, {}).extract(destination) }
      .to raise_error(NativeCoverage::Error, /limits/)
  end
end
