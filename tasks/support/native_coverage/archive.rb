# frozen_string_literal: true

require 'zip'
require 'cgi'

module NativeCoverage
  # Checks all members before writing; report archives never supply executable tasks.
  class Archive
    LIMIT = 32 * 1024 * 1024

    def initialize(path, artifact)
      @path = path
      @artifact = artifact
    end

    def extract(directory)
      verify_digest!
      Zip::File.open(@path) do |zip|
        validate_entries!(zip.entries)
        zip.each { |entry| write_entry(entry, directory) }
      end
      check_links!(directory)
    rescue Zip::Error => e
      raise Error, "Invalid coverage ZIP: #{e.message}"
    end

    private

    def verify_digest!
      raise Error, 'Coverage ZIP exceeds size limit' if File.size(@path) > LIMIT

      digest = @artifact['digest']
      return unless digest
      return if digest == "sha256:#{Digest::SHA256.file(@path).hexdigest}"

      raise Error, 'Coverage artifact digest mismatch'
    end

    def validate_entries!(entries)
      raise Error, 'Coverage archive exceeds extraction limits' if entries.size > 1000 || entries.sum(&:size) > LIMIT
      raise Error, 'Duplicate ZIP paths' unless entries.map(&:name).uniq.size == entries.size

      entries.each { |entry| validate_entry!(entry) }
    end

    def validate_entry!(entry)
      return if entry.file? && entry.name.match?(/\A[\w.-]+\z/) && !%w[. ..].include?(entry.name)

      raise Error, "Unsafe coverage archive member: #{entry.name.inspect}"
    end

    def write_entry(entry, directory)
      data = entry.get_input_stream.read(LIMIT + 1)
      raise Error, 'Coverage member exceeds declared size' unless data.bytesize == entry.size

      File.binwrite(File.join(directory, entry.name), data)
    end

    def check_links!(directory)
      Dir.glob(File.join(directory, '*.html')).each do |page|
        File.read(page).scan(/\b(?:href|src)=["']([^"']+)["']/).flatten.each do |href|
          check_link!(directory, CGI.unescapeHTML(href))
        end
      end
    end

    def check_link!(directory, href)
      uri = URI.parse(href)
      return if uri.scheme || uri.host || uri.path.empty?

      name = URI::DEFAULT_PARSER.unescape(uri.path)
      return if name.match?(/\A[\w.-]+\z/) && File.file?(File.join(directory, name))

      raise Error, "Broken or unsafe report link: #{href}"
    rescue URI::InvalidURIError
      raise Error, "Invalid report link: #{href}"
    end
  end
end
